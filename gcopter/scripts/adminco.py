
import cupy as cp
import math

# 定义 f_f(x, y) 函数
def f_f(x, y):
    return math.factorial(x) / math.factorial(y)

# 定义 C2PVAJS 的实现
def C2PVAJS(T):
    """
    构建一个包含多项式系数的矩阵。
    参数:
    T (float): 时间参数，用于计算矩阵中的多项式系数。
    返回:
    cp.array: (5, 6) one dimensional array
    """
    matrix = cp.array([
        [T**0, T**1, T**2, T**3, T**4, T**5],
        [0, T**0, f_f(2, 1)*T**1, f_f(3, 2)*T**2, f_f(4, 3)*T**3, f_f(5, 4)*T**4],
        [0, 0, f_f(2, 0)*T**0, f_f(3, 1)*T**1, f_f(4, 2)*T**2, f_f(5, 3)*T**3],
        [0, 0, 0, f_f(3, 0)*T**0, f_f(4, 1)*T**1, f_f(5, 2)*T**2],
        [0, 0, 0, 0, f_f(4, 0)*T**0, f_f(5, 1)*T**1]
    ])
    return matrix

def C2PVA(T):
    '''
    
    '''
    matrix = cp.array([
        [1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 2, 0, 0, 0],
        [1, T**1, T**2, T**3, T**4, T**5],
        [0, 1, 2*T**1, 3*T**2, 4*T**3, 5*T**4],
        [0, 0, 2, 6*T**1, 12*T**2, 20*T**3]
    ])
    return matrix


def MINIMUM_JERK(T):
    matrix = cp.array([
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 36, 72*T, 120*T**2],
        [0, 0, 0, 72*T, 192*T**2, 360*T**3],
        [0, 0, 0, 120*T**2, 360*T**3, 720*T**4]
    ])
    return matrix

def update_delta_T(Distance, v_max, acc_max):
    """
    使用梯形法则估算UAV轨迹时间分配（加速、匀速、减速阶段）
    
    :param Distance: 距离（单位：米）
    :param v_max: 最大速度（单位：米/秒）
    :param acc_max: 最大加速度（单位：米/秒²）
    :return: delta_T_i (总时间，单位：秒)
    """
    # 计算加速阶段时间和位移
    t_accel = v_max / acc_max
    d_accel = 0.5 * acc_max * t_accel ** 2  # 加速阶段位移

    # 计算减速阶段时间和位移（与加速阶段相同）
    t_decel = t_accel  # 减速时间等于加速时间
    d_decel = d_accel  # 减速阶段位移等于加速阶段位移

    # 判断是否存在匀速阶段
    d_remaining = Distance - (d_accel + d_decel)
    
    if d_remaining > 0:
        # 存在匀速阶段
        t_cruise = d_remaining / v_max
        t_total = t_accel + t_cruise + t_decel
        delta_T_i = t_total
    else:
        # 不存在匀速阶段，调整最大速度
        v_peak = math.sqrt(acc_max * Distance)
        t_accel = v_peak / acc_max
        t_total = 2 * t_accel
        delta_T_i = t_total
    
    return delta_T_i

class ADMMMinco:

    '''
    
    '''
    _SEG_NUM = 20
    _ORDER = 6
    _DIM = 3
    _CONTINOUS_ORDER = 5
    _LOCAL_VAR_NUM = _SEG_NUM*_ORDER*_DIM

    '''
    parameter
    '''
    RHO = 1.0
    __OPEN_RESIDUAL = True
    _max_vel = 8.0
    _max_acc = 4.0

    '''
    middle value
    '''
    __primal_residual  = cp.array([100]).sum()
    __dual_residual = cp.array([100]).sum()


    _SEG_AXIS = 0
    _ROW_AXIS = 1
    _COL_AXIS = 2


    def __init__(self,
                 routes:cp.array,
                 initialPVA,
                 endPVA,
                 OPEN_RESIDUAL = True,
                 MASK = True,
                 HEAD_TAIL_CONNECTED = True
                 ):
        
        '''
        routes : (21,3)
        mapping: (18,18)
        ed     : (20,6*3)

        Q      : (20,6*3,6*3)
        M_s    : (20,10*3,6*3)
        M_s1/2 : (20,5*3,6*3)

        t      : (20,)

        x:  (20,6*3,1)
        z:  (21,5*3,1)
        Q:  (20,6*3,6*3)
        M_s: (10*3,6*3)

        M_s1: (5*3,6*3)
        M_s2: (5*3,6*3)

        '''
        self._SEG_NUM = (routes[:,0]).shape[0]-1

        self._X_SHAPE = (self._SEG_NUM,self._ORDER*self._DIM,1)
        self._Z_SHAPE = (self._SEG_NUM+1,self._CONTINOUS_ORDER*self._DIM)
        self._Z_HAT_SHAPE = (self._SEG_NUM,2*self._CONTINOUS_ORDER*self._DIM,1)
        self._M_TRANSPOSE = (self._SEG_AXIS,self._COL_AXIS,self._ROW_AXIS)

        self.x = cp.zeros(self._X_SHAPE)
        self.z = cp.zeros(self._Z_SHAPE)
        self.z_mask = cp.zeros(self._Z_SHAPE,dtype=bool)
        self.z_hat = cp.zeros(self._Z_HAT_SHAPE)
        self.u = cp.zeros(self._Z_HAT_SHAPE)

        self.Q = cp.zeros((
            self._SEG_NUM,self._ORDER*self._DIM, self._ORDER*self._DIM
        ))
        self.M_s = cp.zeros((
            self._SEG_NUM,self._CONTINOUS_ORDER*self._DIM*2, self._ORDER*self._DIM
        ))

        self.M_s1 = cp.zeros((
            self._SEG_NUM,self._CONTINOUS_ORDER*self._DIM,self._ORDER*self._DIM
        ))

        self.M_s2 = cp.zeros((
            self._SEG_NUM,self._CONTINOUS_ORDER*self._DIM,self._ORDER*self._DIM
        ))

        self.T = cp.ones((self._SEG_NUM),dtype=float)


        #   ed[i]:
        #         routes[i],
        #         [0,0,0],
        #         [0,0,0],
        #         routes[i+1],
        #         [0,0,0],
        #         [0,0,0]
        #     

        ed = cp.zeros((self._SEG_NUM,self._ORDER*self._DIM))  # (20, 18)

        # ed initialization
        ed[:,0] = routes[:-1,0]
        ed[:,6] = routes[:-1,1]
        ed[:,12] = routes[:-1,2]
        ed[:,3] = routes[1:,0]
        ed[:,9] = routes[1:,1]
        ed[:,15] = routes[1:,2]

        # ed: (20,18)
        # mapping: (20,18,18)
        # construct pvajs matrix
        '''
        [ ----------  0  0 ]
        [ ----------  0  0 ]
        [ 0 ---------- 0 ]
        [ 0 ---------- 0 ]
        [ 0  0 ------------ ]
        [ 0  0 ------------ ]
        '''
        # M_s : (30, 18)
        # M_s1: (15, 18)

        # for i in range(self._DIM):
        #     self.M_s[i*2*self._CONTINOUS_ORDER:(i*2+1)*self._CONTINOUS_ORDER ,i*self._ORDER  :(i+1)*self._ORDER] = C2PVAJS(0)
        #     self.M_s[(i*2+1)*self._CONTINOUS_ORDER:(i*2+2)*self._CONTINOUS_ORDER, i*self._ORDER  :(i+1)*self._ORDER] = C2PVAJS(self._DELTA_T)

        #     self.M_s1[i*self._CONTINOUS_ORDER:(i+1)*self._CONTINOUS_ORDER ,i*self._ORDER:(i+1)*self._ORDER] = C2PVAJS(0)

        #     self.M_s2[i*self._CONTINOUS_ORDER:(i+1)*self._CONTINOUS_ORDER ,i*self._ORDER:(i+1)*self._ORDER] = C2PVAJS(self._DELTA_T)

        #     self.Q[i*self._ORDER:(i+1)*self._ORDER  ,  i*self._ORDER:(i+1)*self._ORDER] = MINIMUM_JERK(self._DELTA_T)

        pva2c = cp.zeros((self._SEG_NUM,self._ORDER*self._DIM,self._ORDER*self._DIM))

        for i in range(self._SEG_NUM):

            # distance = cp.linalg.norm(routes[i+1] - routes[i])
            # dt = update_delta_T(distance,self._max_vel,self._max_acc)
            # dt = 0.03125
            dt = 1
            
            self.T[i] = dt

            pva2c[i] = cp.kron(cp.eye(3),cp.linalg.inv(C2PVA(dt)))

            self.M_s[i] = cp.kron(cp.eye(self._DIM),
                            cp.concatenate([C2PVAJS(0),C2PVAJS(dt)],axis=0)) #(30, 18)
            
            self.M_s1[i] = cp.kron(cp.eye(self._DIM),C2PVAJS(0)) #(15, 18)

            self.M_s2[i] = cp.kron(cp.eye(self._DIM),C2PVAJS(dt)) #(15, 18)

            self.Q[i] = cp.kron(cp.eye(self._DIM),MINIMUM_JERK(dt)) #(18,18)

        
        # x initialization
        # ed   :(20, 18)
        # c2pva:(20, 18, 18)
        # print("ed:",ed.shape,"pva2c:",pva2c.shape)
        # self.x = ed @ pva2c.transpose(self._SEG_AXIS,self._COL_AXIS,self._ROW_AXIS)  # x:(20,18) = ed @ M^T
        self.x = pva2c @ ed.reshape(self._X_SHAPE) #(20,18,1)
        
        # z initialization
        # x (20, 18)
        # z^ (20, 30)
        # m_S (20, 30, 18)
        # print("x:",self.x.shape,"M_s:",self.M_s.shape)

        # self.z_hat = self.x @ self.M_s.transpose(self._SEG_AXIS,self._COL_AXIS,self._ROW_AXIS)
        self.z_hat = self.M_s @ self.x #(20,30,1)

        # Z (21,15)
        # self.z[:self._SEG_NUM] = self.x @ self.M_s1.transpose(self._SEG_AXIS,self._COL_AXIS,self._ROW_AXIS)
        # self.z[self._SEG_NUM] = self.x[self._SEG_NUM - 1].reshape(1,self._DIM * self._ORDER) @ self.M_s2[self._SEG_NUM - 1].transpose()
        print("x:",self.x.shape)
        self.z[:self._SEG_NUM] = (self.M_s1 @ self.x).reshape(self._SEG_NUM,self._CONTINOUS_ORDER*self._DIM)
        self.z[self._SEG_NUM] = (self.M_s2[self._SEG_NUM-1] @ self.x[self._SEG_NUM - 1]).reshape(self._Z_SHAPE[1:])

        self.z_mask[0] = not HEAD_TAIL_CONNECTED
        self.z_mask[self._SEG_NUM] = not HEAD_TAIL_CONNECTED
        # construct z masking matrix
        indices = cp.arange(self._CONTINOUS_ORDER * self._DIM)
        self.z_mask[:,(cp.mod(indices,5) == 0)] = MASK

        self.__OPEN_RESIDUAL = OPEN_RESIDUAL


    def update_x(self):

        '''
        x:  (20,6*3)
        Q:  (6*3,6*3)
        M_s^i: (15,6*3)
        M_s: (30,6*3)

        u: (20,10*3)
        z: (21,5*3)
        z^: (20,10*3)
        '''

        # p: (20,6*3,6*3)
        P = 2* self.Q + self.RHO * self.M_s.transpose(self._M_TRANSPOSE) @ self.M_s


        # print("u:",self.u.shape,"z_hat:",self.z_hat.shape,"M_s:",self.M_s.shape)
        q = self.RHO * self.M_s.transpose(self._M_TRANSPOSE) @ (self.u - self.z_hat)

        # P (20,6*3,6*3)
        # q (20,6*3)
        # x: (20,6*3)

        # self.x = (- cp.linalg.inv(P) @ q.reshape(self._SEG_NUM,self._ORDER*self._DIM,1).tranpose()).reshape(self._SEG_NUM,self._ORDER*self._DIM)
        self.x = - cp.linalg.inv(P) @ q
        # self.x = x_vec.reshape(self._SEG_NUM,self._ORDER*self._DIM)


        ## Debug show the value of z
        # print("z in segement 1:2", self.x[0][12:18], self.x[1][12:18])

    def update_z(self):
        
        '''
        z: (21,5*3)
        z_hat: (20,30,1)
        '''

        z_hat_1 = self.M_s1 @ self.x  #(20,15,1)
        z_hat_2 = self.M_s2 @ self.x

        if(self.__OPEN_RESIDUAL):
            '''
            x: (20, 6*3, 1)
            M_s1 :(3*5, 6*3)
            '''     
            # (19, 3*5, 1)  ->    1
            self.__primal_residual = ((z_hat_1[1:] - z_hat_2[:-1])**2).sum()

        # z_hat_1 = self.x @ self.M_s1.transpose(self._SEG_AXIS,self._COL_AXIS,self._ROW_AXIS)  #(20,15)
        # z_hat_2 = self.x @ self.M_s2.transpose(self._SEG_AXIS,self._COL_AXIS,self._ROW_AXIS)  #(20,15)
        # self.z[1:-1] = 0.5 *(z_hat_1[1:] + z_hat_2[:-1])  #(21,15)

        # print("z_hat_1:",z_hat_1.shape,"z_hat_2:",z_hat_2.shape)
        consensus_z = 0.5 *(z_hat_1[1:] + z_hat_2[:-1]).reshape(self._SEG_NUM-1,self._CONTINOUS_ORDER*self._DIM)
        self.z[1:-1] = cp.where(self.z_mask[1:-1] == 1, self.z[1:-1], consensus_z)

        z_loop = 0.5 * (z_hat_1[0]+z_hat_2[self._SEG_NUM-1]).reshape(self._Z_SHAPE[1:])
        self.z[0] = cp.where(self.z_mask[0] == 1, self.z[0], z_loop)
        self.z[-1] = cp.where(self.z_mask[-1] == 1, self.z[-1], z_loop)

        # merge z
        z_temp = self.z.reshape(self._SEG_NUM+1,self._DIM,self._CONTINOUS_ORDER) # (21,3,5)
        
        z_hat_now = cp.concatenate((z_temp[:-1],z_temp[1:]),axis=2)  #(20,3,10)

        if(self.__OPEN_RESIDUAL):
            # count dual residual

            # z(21,5*3)
            # z^ (20,30,1)
            # M_s (30,6*3)

            # (20,18,1)
            z_hat_before = self.z_hat.reshape(self._SEG_NUM,self._DIM,2*self._CONTINOUS_ORDER)  #(20,3,10)
            self.__dual_residual = (
                (self.RHO**2 * \
                 self.M_s.transpose(self._M_TRANSPOSE)  @ \
                (z_hat_now-z_hat_before).reshape(self._Z_HAT_SHAPE))**2 \
                ).sum()


        self.z_hat = z_hat_now.reshape(self._Z_HAT_SHAPE)

    def update_u(self):
        
        # u: (20,10*3)
        # M_s: (30,6*3)
        # x: (20,6*3)
        # z^: (20,10*3)
        
        # self.u = (u_vec + self.M_s @ x_vec).reshape(self._SEG_NUM,self._CONTINOUS_ORDER*2*self._DIM) - self.z_hat
        self.u = self.u + self.M_s @ self.x - self.z_hat

    def get_waypoints(self,i,flag):
        '''
        flag: 0 for M_s1
              1 for M_s2
        '''
        if(flag):
            # return self.x[i] @ self.M_s1.transpose(self._SEG_AXIS,self._COL_AXIS,self._ROW_AXIS)
            return self.M_s1[i] @ self.x[i]
        else:
            # return self.x[i] @ self.M_s2.transpose(self._SEG_AXIS,self._COL_AXIS,self._ROW_AXIS)
            return self.M_s2[i] @ self.x[i]

    # calculate primal/dual residual
    def get_residual(self):
        if(self.__OPEN_RESIDUAL):
            # print("primal residual",type(self.__primal_residual),"primal residual get",type(self.__primal_residual.get()),"shape:",self.__primal_residual.get().shape,"primal residual get get",type(self.__primal_residual.get().item()))
            return (self.__primal_residual.get().item(), self.__dual_residual.get().item())
        else:
            return (math.inf,math.inf)
    


    def get_traj(self):
        '''
        data allocated in memory
        x: (SEG_NUM , ORDER * DIM)
        '''
        return self.x.get()
    
    def get_coff(self,dim,inverse:bool = False):
        # Advance indexing
        indices = cp.arange(self._ORDER * self._DIM)
        bool_mask = (indices < (dim+1) * self._ORDER) & (indices >= dim * self._ORDER)
        # print("type",self.x[:,bool_mask].shape)
        # print(self.x[:,bool_mask][0])
        # print(cp.flip(self.x[:,bool_mask],axis=-1)[0])

        # N 6 1
        if(inverse):
            return cp.flip(self.x[:,bool_mask],axis=1).flatten().get()
        else:
            return self.x[:,bool_mask].flatten().get()
        
    
    def get_t(self):
        return self.T.get()
    
    def get_z(self):
        return self.z.get()
    
    def get_cost(self):
        '''
        cost : (20,1)
        x: (20,6*3)
        Q: (20,6*3,6*3)
        '''
        # x_vec = self.x.reshape(
        #     self._SEG_NUM,
        #     self._ORDER*self._DIM,
        #     1
        # )
        return (self.x.transpose(self._M_TRANSPOSE) @ self.Q @ self.x).sum().get()