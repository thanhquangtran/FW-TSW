import math
import torch


class TWConcurrentLines:
    """
    Tree-Sliced Wasserstein distance on concurrent-line trees.

    Supports linear, polynomial, circular, and power-augmented defining functions
    with uniform or distance-based mass splitting.

    Args:
        ntrees: Number of trees.
        nlines: Number of lines per tree.
        p: Order of the norm.
        delta: Softmax temperature scale for distance-based mass splitting.
        mass_division: 'uniform' or 'distance_based'.
        ftype: Defining function type ('linear', 'poly', 'circular', 'pow', 'circular_concentric').
        d: Ambient dimension (for 'poly'/'pow' features).
        degree: Polynomial degree (for 'poly').
        radius: Radius (for 'circular').
        pow_beta: Mixing coefficient (for 'pow').
        device: Torch device string.
    """

    def __init__(
        self, ntrees=1000, nlines=5, p=2, delta=2,
        mass_division='distance_based', ftype='linear',
        d=3, degree=3, radius=2.0, pow_beta=1, device="cuda",
    ):
        self.ntrees = ntrees
        self.device = device
        self.nlines = nlines
        self.p = p
        self.delta = delta
        self.mass_division = mass_division

        self.ftype = ftype
        self.d = d
        self.degree = degree
        self.radius = radius
        self.pow_beta = pow_beta

        if self.ftype == 'pow':
            self.mapping = lambda X: X + self.pow_beta * X ** 3
            self.dtheta = d
        elif self.ftype == 'poly':
            self.powers = TWConcurrentLines.get_powers(d, degree).to(device)
            self.mapping = lambda X: TWConcurrentLines.poly_features(X, self.powers)
            self.dtheta = self.powers.shape[1]
        else:
            self.dtheta = d

        assert self.mass_division in ['uniform', 'distance_based'], \
            "Invalid mass division. Must be one of 'uniform', 'distance_based'"
        assert self.ftype in ['linear', 'poly', 'circular', 'pow', 'circular_concentric'], \
            "Invalid ftype. Must be one of 'linear', 'poly', 'circular', 'pow', 'circular_concentric'"

    def __call__(self, X, Y, theta, intercept, total_mass_X=1, total_mass_Y=1):
        X = X.to(self.device)
        Y = Y.to(self.device)

        N, dn = X.shape
        M, dm = Y.shape
        assert dn == dm

        return self.compute_tw(X, Y, theta, intercept, total_mass_X, total_mass_Y)

    def compute_tw(self, X, Y, theta, intercept, total_mass_X=1, total_mass_Y=1):
        if self.ftype in ('poly', 'pow'):
            X = self.mapping(X)
            Y = self.mapping(Y)

        mass_X, axis_coordinate_X = self.project(X, theta=theta, intercept=intercept)
        mass_X = mass_X * total_mass_X
        mass_Y, axis_coordinate_Y = self.project(Y, theta=theta, intercept=intercept)
        mass_Y = mass_Y * total_mass_Y
        tw = self.tw_concurrent_lines(mass_X, mass_Y, axis_coordinate_X, axis_coordinate_Y)[0]
        return tw

    def tw_concurrent_lines(self, mass_X, mass_Y, axis_coordinate_X, axis_coordinate_Y):
        """
        Compute the tree-Wasserstein distance on concurrent-line trees.

        Args:
            mass_X: (num_trees, num_lines, num_points_X)
            mass_Y: (num_trees, num_lines, num_points_Y)
            axis_coordinate_X: (num_trees, num_lines, num_points_X)
            axis_coordinate_Y: (num_trees, num_lines, num_points_Y)
        """
        combined_axis_coordinate = torch.cat((axis_coordinate_X, axis_coordinate_Y), dim=2)
        mass_XY = torch.cat((mass_X, -mass_Y), dim=2)

        coord_sorted, indices = torch.sort(combined_axis_coordinate, dim=-1)
        num_trees, num_lines = mass_XY.shape[0], mass_XY.shape[1]

        sub_mass = torch.gather(mass_XY, 2, indices)
        sub_mass_target_cumsum = torch.cumsum(sub_mass, dim=-1)

        if self.ftype not in ('circular_concentric', 'circular'):
            sub_mass_right_cumsum = sub_mass + torch.sum(sub_mass, dim=-1, keepdim=True) - sub_mass_target_cumsum
            sub_mass_target_cumsum = torch.where(coord_sorted > 0, sub_mass_right_cumsum, sub_mass_target_cumsum)

        if self.ftype != 'circular_concentric':
            root = torch.zeros(num_trees, num_lines, 1, device=self.device)
            root_indices = torch.searchsorted(coord_sorted, root)
            coord_sorted_with_root = torch.zeros(num_trees, num_lines, mass_XY.shape[2] + 1, device=self.device)
            edge_mask = torch.ones_like(coord_sorted_with_root, dtype=torch.bool)
            edge_mask.scatter_(2, root_indices, False)
            coord_sorted_with_root[edge_mask] = coord_sorted.flatten()
            edge_length = coord_sorted_with_root[:, :, 1:] - coord_sorted_with_root[:, :, :-1]
        else:
            prepend_tensor = torch.zeros((num_trees, 1, 1), device=coord_sorted.device)
            coord_sorted_with_prepend = torch.cat([prepend_tensor, coord_sorted], dim=-1)
            edge_length = coord_sorted_with_prepend[..., 1:] - coord_sorted_with_prepend[..., :-1]

        subtract_mass = (torch.abs(sub_mass_target_cumsum) ** self.p) * edge_length
        subtract_mass_sum = torch.sum(subtract_mass, dim=[-1, -2])
        tw = torch.mean(subtract_mass_sum) ** (1 / self.p)

        return tw, sub_mass_target_cumsum, edge_length

    def project(self, input, theta, intercept):
        N = input.shape[0]
        num_trees = theta.shape[0]
        num_lines = theta.shape[1]

        input_translated = input - intercept
        if self.ftype == 'circular':
            axis_coordinate = torch.norm(input_translated.unsqueeze(1) - theta.unsqueeze(2) * self.radius, dim=-1)
        elif self.ftype == 'circular_concentric':
            axis_coordinate = torch.norm(input_translated, dim=-1).unsqueeze(1)
        else:
            axis_coordinate = torch.matmul(theta, input_translated.transpose(1, 2))

        if self.mass_division == 'uniform':
            mass_input = torch.ones((num_trees, num_lines, N), device=self.device) / (N * num_lines)
        elif self.mass_division == 'distance_based':
            if self.ftype == 'circular_concentric':
                input_projected_translated = torch.einsum('tlb,tld->tlbd', axis_coordinate.repeat(1, num_lines, 1), theta)
            else:
                input_projected_translated = torch.einsum('tlb,tld->tlbd', axis_coordinate, theta)
            dist = torch.norm(input_projected_translated - input_translated.unsqueeze(1), dim=-1)
            weight = -self.delta * dist
            mass_input = torch.softmax(weight, dim=-2) / N

        return mass_input, axis_coordinate

    @staticmethod
    def get_power_generator(dim, degree):
        if dim == 1:
            yield (degree,)
        else:
            for value in range(degree + 1):
                for permutation in TWConcurrentLines.get_power_generator(dim - 1, degree - value):
                    yield (value,) + permutation

    @staticmethod
    def get_powers(dim, degree):
        powers = TWConcurrentLines.get_power_generator(dim, degree)
        return torch.stack([torch.tensor(p) for p in powers], dim=1)

    @staticmethod
    def homopoly(dim, degree):
        return int(
            math.factorial(degree + dim - 1)
            / (math.factorial(degree) * math.factorial(dim - 1))
        )

    @staticmethod
    def poly_features(input, powers):
        return torch.pow(input.unsqueeze(-1), powers.unsqueeze(0)).prod(dim=1)


class DbTSW(TWConcurrentLines):
    """Distance-based Tree-Sliced Wasserstein (linear ftype, distance_based mass)."""

    def __init__(self, ntrees=1000, nlines=5, p=2, delta=2, device="cuda"):
        super().__init__(
            ntrees=ntrees, nlines=nlines, p=p, delta=delta,
            mass_division='distance_based', ftype='linear', device=device,
        )


class FWTSW(TWConcurrentLines):
    """Fermat-Weber Tree-Sliced Wasserstein (convenience alias for DbTSW)."""

    def __init__(self, ntrees=1000, nlines=5, p=2, delta=2, device="cuda"):
        super().__init__(
            ntrees=ntrees, nlines=nlines, p=p, delta=delta,
            mass_division='distance_based', ftype='linear', device=device,
        )
