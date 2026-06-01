"""GPU (CuPy) implementation of the TOP ADMM-MinCO trajectory optimizer.

This mirrors the C++ TopOptimizer: a MinCO trajectory is split into segments and
the continuity constraints between segments are enforced with ADMM (consensus on
the shared PVAJS boundary states). All per-segment matrices are batched so every
update runs as a single CuPy kernel over the whole trajectory.
"""

import math

import cupy as cp


def _ratio(x, y):
    """factorial(x) / factorial(y), used to build the derivative coefficients."""
    return math.factorial(x) / math.factorial(y)


def C2PVAJS(T):
    """Map polynomial coefficients to position/vel/acc/jerk/snap at time ``T``.

    Returns a (5, 6) matrix.
    """
    return cp.array([
        [T**0, T**1, T**2, T**3, T**4, T**5],
        [0, T**0, _ratio(2, 1)*T**1, _ratio(3, 2)*T**2, _ratio(4, 3)*T**3, _ratio(5, 4)*T**4],
        [0, 0, _ratio(2, 0)*T**0, _ratio(3, 1)*T**1, _ratio(4, 2)*T**2, _ratio(5, 3)*T**3],
        [0, 0, 0, _ratio(3, 0)*T**0, _ratio(4, 1)*T**1, _ratio(5, 2)*T**2],
        [0, 0, 0, 0, _ratio(4, 0)*T**0, _ratio(5, 1)*T**1]
    ])


def C2PVA(T):
    """Boundary (P, V, A at t=0 and t=T) to coefficient map, a (6, 6) matrix."""
    return cp.array([
        [1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 2, 0, 0, 0],
        [1, T**1, T**2, T**3, T**4, T**5],
        [0, 1, 2*T**1, 3*T**2, 4*T**3, 5*T**4],
        [0, 0, 2, 6*T**1, 12*T**2, 20*T**3]
    ])


def MINIMUM_JERK(T):
    """Minimum-jerk cost Hessian for a single 1-D segment, a (6, 6) matrix."""
    return cp.array([
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 36, 72*T, 120*T**2],
        [0, 0, 0, 72*T, 192*T**2, 360*T**3],
        [0, 0, 0, 120*T**2, 360*T**3, 720*T**4]
    ])


class TopOptimizer:
    """Batched ADMM solver for a piecewise 5th-order MinCO trajectory.

    Shapes (SEG = number of segments):
        x      (SEG, 6*3, 1)        per-segment polynomial coefficients
        z      (SEG+1, 5*3)         consensus boundary states (PVAJS)
        z_hat  (SEG, 2*5*3, 1)      both ends of every segment
        u      (SEG, 2*5*3, 1)      ADMM scaled dual variable
        Q      (SEG, 6*3, 6*3)      minimum-jerk cost
        M_s    (SEG, 2*5*3, 6*3)    coeff -> both-end boundary states
        M_s1/2 (SEG, 5*3, 6*3)      coeff -> start / end boundary states
    """

    _ORDER = 6
    _DIM = 3
    _CONTINOUS_ORDER = 5

    RHO = 1.0

    _SEG_AXIS = 0
    _ROW_AXIS = 1
    _COL_AXIS = 2

    def __init__(self,
                 routes: cp.array,
                 initialPVA,
                 endPVA,
                 OPEN_RESIDUAL=True,
                 MASK=True,
                 HEAD_TAIL_CONNECTED=True):
        self._SEG_NUM = routes[:, 0].shape[0] - 1
        self.__OPEN_RESIDUAL = OPEN_RESIDUAL
        self.__primal_residual = cp.array([100]).sum()
        self.__dual_residual = cp.array([100]).sum()

        self._X_SHAPE = (self._SEG_NUM, self._ORDER*self._DIM, 1)
        self._Z_SHAPE = (self._SEG_NUM+1, self._CONTINOUS_ORDER*self._DIM)
        self._Z_HAT_SHAPE = (self._SEG_NUM, 2*self._CONTINOUS_ORDER*self._DIM, 1)
        self._M_TRANSPOSE = (self._SEG_AXIS, self._COL_AXIS, self._ROW_AXIS)

        self.z = cp.zeros(self._Z_SHAPE)
        self.z_mask = cp.zeros(self._Z_SHAPE, dtype=bool)
        self.u = cp.zeros(self._Z_HAT_SHAPE)

        self.M_s = cp.zeros((self._SEG_NUM, self._CONTINOUS_ORDER*self._DIM*2, self._ORDER*self._DIM))
        self.M_s1 = cp.zeros((self._SEG_NUM, self._CONTINOUS_ORDER*self._DIM, self._ORDER*self._DIM))
        self.M_s2 = cp.zeros((self._SEG_NUM, self._CONTINOUS_ORDER*self._DIM, self._ORDER*self._DIM))
        self.Q = cp.zeros((self._SEG_NUM, self._ORDER*self._DIM, self._ORDER*self._DIM))
        self.T = cp.ones((self._SEG_NUM), dtype=float)

        # Boundary positions per segment: [start_xyz, 0, 0, end_xyz, 0, 0] laid
        # out as (SEG, 6*3) -> columns 0/6/12 = start xyz, 3/9/15 = end xyz.
        ed = cp.zeros((self._SEG_NUM, self._ORDER*self._DIM))
        ed[:, 0] = routes[:-1, 0]
        ed[:, 6] = routes[:-1, 1]
        ed[:, 12] = routes[:-1, 2]
        ed[:, 3] = routes[1:, 0]
        ed[:, 9] = routes[1:, 1]
        ed[:, 15] = routes[1:, 2]

        pva2c = cp.zeros((self._SEG_NUM, self._ORDER*self._DIM, self._ORDER*self._DIM))
        for i in range(self._SEG_NUM):
            dt = 1
            self.T[i] = dt
            pva2c[i] = cp.kron(cp.eye(3), cp.linalg.inv(C2PVA(dt)))
            self.M_s[i] = cp.kron(cp.eye(self._DIM), cp.concatenate([C2PVAJS(0), C2PVAJS(dt)], axis=0))
            self.M_s1[i] = cp.kron(cp.eye(self._DIM), C2PVAJS(0))
            self.M_s2[i] = cp.kron(cp.eye(self._DIM), C2PVAJS(dt))
            self.Q[i] = cp.kron(cp.eye(self._DIM), MINIMUM_JERK(dt))

        # Initialise x from the boundary positions, then derive z / z_hat from x.
        self.x = pva2c @ ed.reshape(self._X_SHAPE)
        self.z_hat = self.M_s @ self.x
        self.z[:self._SEG_NUM] = (self.M_s1 @ self.x).reshape(self._SEG_NUM, self._CONTINOUS_ORDER*self._DIM)
        self.z[self._SEG_NUM] = (self.M_s2[self._SEG_NUM-1] @ self.x[self._SEG_NUM-1]).reshape(self._Z_SHAPE[1:])

        # Mask out the boundary rows that stay fixed: optionally the head/tail of
        # the whole trajectory, and always the position rows (every 5th state).
        self.z_mask[0] = not HEAD_TAIL_CONNECTED
        self.z_mask[self._SEG_NUM] = not HEAD_TAIL_CONNECTED
        indices = cp.arange(self._CONTINOUS_ORDER * self._DIM)
        self.z_mask[:, (cp.mod(indices, 5) == 0)] = MASK

    def update_x(self):
        """Solve the per-segment quadratic for x given the current z and u."""
        P = 2*self.Q + self.RHO * self.M_s.transpose(self._M_TRANSPOSE) @ self.M_s
        q = self.RHO * self.M_s.transpose(self._M_TRANSPOSE) @ (self.u - self.z_hat)
        self.x = - cp.linalg.inv(P) @ q

    def update_z(self):
        """Average the two boundary estimates into the consensus z (masked)."""
        z_hat_1 = self.M_s1 @ self.x
        z_hat_2 = self.M_s2 @ self.x

        if self.__OPEN_RESIDUAL:
            self.__primal_residual = ((z_hat_1[1:] - z_hat_2[:-1])**2).sum()

        consensus_z = 0.5 * (z_hat_1[1:] + z_hat_2[:-1]).reshape(
            self._SEG_NUM-1, self._CONTINOUS_ORDER*self._DIM)
        self.z[1:-1] = cp.where(self.z_mask[1:-1] == 1, self.z[1:-1], consensus_z)

        z_loop = 0.5 * (z_hat_1[0] + z_hat_2[self._SEG_NUM-1]).reshape(self._Z_SHAPE[1:])
        self.z[0] = cp.where(self.z_mask[0] == 1, self.z[0], z_loop)
        self.z[-1] = cp.where(self.z_mask[-1] == 1, self.z[-1], z_loop)

        # Rebuild z_hat (both ends per segment) from the per-boundary z.
        z_temp = self.z.reshape(self._SEG_NUM+1, self._DIM, self._CONTINOUS_ORDER)
        z_hat_now = cp.concatenate((z_temp[:-1], z_temp[1:]), axis=2)

        if self.__OPEN_RESIDUAL:
            z_hat_before = self.z_hat.reshape(self._SEG_NUM, self._DIM, 2*self._CONTINOUS_ORDER)
            self.__dual_residual = (
                (self.RHO**2 * self.M_s.transpose(self._M_TRANSPOSE)
                 @ (z_hat_now - z_hat_before).reshape(self._Z_HAT_SHAPE))**2
            ).sum()

        self.z_hat = z_hat_now.reshape(self._Z_HAT_SHAPE)

    def update_u(self):
        """ADMM scaled dual update."""
        self.u = self.u + self.M_s @ self.x - self.z_hat

    def get_residual(self):
        """(primal, dual) residual; (inf, inf) if residual tracking is off."""
        if self.__OPEN_RESIDUAL:
            return (self.__primal_residual.get().item(), self.__dual_residual.get().item())
        return (math.inf, math.inf)

    def get_traj(self):
        """Coefficients as a host array of shape (SEG, ORDER*DIM)."""
        return self.x.get()

    def get_coff(self, dim, inverse: bool = False):
        """Flattened coefficients for one dimension (0=x, 1=y, 2=z).

        ``inverse`` flips each segment's 6 coefficients (descending power order).
        """
        indices = cp.arange(self._ORDER * self._DIM)
        bool_mask = (indices < (dim+1) * self._ORDER) & (indices >= dim * self._ORDER)
        if inverse:
            return cp.flip(self.x[:, bool_mask], axis=1).flatten().get()
        return self.x[:, bool_mask].flatten().get()

    def get_t(self):
        return self.T.get()

    def get_cost(self):
        """Total minimum-jerk cost x^T Q x summed over all segments."""
        return (self.x.transpose(self._M_TRANSPOSE) @ self.Q @ self.x).sum().get()
