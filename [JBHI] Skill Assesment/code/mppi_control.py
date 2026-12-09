import torch
import matplotlib.pyplot as plt

# ==============================
# Dynamics
# ==============================
def bronchoscope_step(q, u, dt):
    """ One-step update of bronchoscope kinematics. """
    x, y, z, phi, theta = q.T
    v, omega, gamma = u.T

    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    cos_p = torch.cos(phi)
    sin_p = torch.sin(phi)

    x_new = x + v * cos_t * dt
    y_new = y + v * sin_t * cos_p * dt
    z_new = z + v * sin_t * sin_p * dt
    phi_new   = phi   + omega * dt
    theta_new = theta + gamma * dt

    return torch.stack([x_new, y_new, z_new, phi_new, theta_new], dim=1)


def bronchoscope_rollout(q0, U, dt):
    """
    Rollout bronchoscope trajectories for a batch of control sequences.

    q0 : (N, 5)
    U  : (N, T, 3)
    dt : float
    Returns: q_traj (N, T+1, 5)
    """
    N, T, _ = U.shape
    q_traj = torch.zeros((N, T+1, 5), device=q0.device)
    q_traj[:, 0] = q0

    for t in range(T):
        q_traj[:, t+1] = bronchoscope_step(q_traj[:, t], U[:, t], dt)

    return q_traj


# ==============================
# MPPI Controller
# ==============================
class MPPIController:
    def __init__(self, horizon=80, num_samples=2048, lambda_=1.0, dt=0.05, device="cpu"):
        self.horizon = horizon
        self.num_samples = num_samples
        self.lambda_ = lambda_  # temperature
        self.dt = dt
        self.device = device

        # nominal control sequence (warm-start)
        self.u_nominal = torch.zeros((horizon, 3), device=device)

    def cost_function(self, q_traj, target, U=None):
        """
        q_traj : (N, T+1, 5)
        target : (3,) desired [x,y,z]
        U      : (N, T, 3) optional control sequences
        Returns: (N,) costs
        """
        # path-following cost (sum of distances)
        dist = torch.norm(q_traj[:, :, 0:3] - target[None, None, :], dim=2)
        cost = dist.sum(dim=1)

        # small control penalty
        if U is not None:
            cost += 0.01 * (U**2).sum(dim=(1,2))

        return cost

    def control(self, q0, target):
        """
        Compute optimal control for current state.
        q0     : (5,) current state
        target : (3,) target position
        Returns: (3,) optimal control [v, omega, gamma]
        """
        q0_batch = q0[None, :].repeat(self.num_samples, 1)

        # sample noise around nominal
        noise = torch.randn((self.num_samples, self.horizon, 3), device=self.device)
        U = self.u_nominal[None, :, :] + noise
        U = torch.clamp(U, -1.0, 1.0)  # enforce bounds

        # rollout
        q_traj = bronchoscope_rollout(q0_batch, U, self.dt)

        # costs
        costs = self.cost_function(q_traj, target, U)

        # importance weights
        beta = costs.min()
        weights = torch.exp(-(costs - beta) / self.lambda_)
        weights = weights / (weights.sum() + 1e-8)

        # weighted average of controls
        U_weighted = (weights[:, None, None] * U).sum(dim=0)

        # shift sequence for warm-start
        self.u_nominal = torch.cat([U_weighted[1:], torch.zeros(1, 3, device=self.device)], dim=0)

        return U_weighted[0]  # first action


# ==============================
# Helper for equal 3D axes
# ==============================
def set_axes_equal(ax):
    """Make 3D plot axes have equal scale."""
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    y_range = abs(y_limits[1] - y_limits[0])
    z_range = abs(z_limits[1] - z_limits[0])

    max_range = max([x_range, y_range, z_range]) / 2.0
    mid_x = sum(x_limits) / 2.0
    mid_y = sum(y_limits) / 2.0
    mid_z = sum(z_limits) / 2.0

    ax.set_xlim3d([mid_x - max_range, mid_x + max_range])
    ax.set_ylim3d([mid_y - max_range, mid_y + max_range])
    ax.set_zlim3d([mid_z - max_range, mid_z + max_range])


# ==============================
# Example run
# ==============================
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Initial state
    q = torch.tensor([0., 0., 0., 0., 0.], device=device)

    # Target position
    target = torch.tensor([5., 1., -3.], device=device)

    controller = MPPIController(horizon=80, num_samples=3000, lambda_=1.0, dt=0.05, device=device)

    traj = [q.cpu().numpy()]
    for step in range(200):  # max steps
        u = controller.control(q, target)
        q = bronchoscope_step(q[None, :], u[None, :], dt=0.05)[0]
        traj.append(q.cpu().numpy())

        # stop if close enough
        if torch.norm(q[0:3] - target).item() < 0.1:
            print(f"Reached target in {step} steps")
            break

    traj = torch.tensor(traj)

    # plot trajectory
    fig = plt.figure(figsize=(6,5))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(traj[:,0], traj[:,1], traj[:,2], 'b-o')
    ax.scatter(*target.cpu().tolist(), c='r', marker='x', s=100, label='Target')
    set_axes_equal(ax)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.legend()
    plt.show()
