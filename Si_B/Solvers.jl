using ACEfit,Krylov,IterativeSolvers,LinearAlgebra

### LSRN CSSVDP-LSQR RandomSVD算法的实现

# LSRN 以零向量作为初始猜测
function LSRN_lsqr(A,b;rtol=1e-15,atol=1e-6,btol=1e-6,damp=0.0,conlim=1e8
                   ,maxiter=100000,gamma=3)
    
    # 生成高斯矩阵S，计算A_ = S * A 
    m,n = size(A);
    s = gamma * n;
    S = randn(s,m);
    A_ = S * A;

    # 计算A_的SVD，生成预处理矩阵B
    _, D_, V_ = LinearAlgebra.svd(A_);
    Index_r = findall(x -> x > rtol, D_);
    D = D_[Index_r];
    V = V_[:, Index_r];
    B  = A * V * Diagonal(1 ./ D);

    # 迭代求解预处理后的问题
    x,ch= IterativeSolvers.lsqr(B, b;damp=damp,log=true,atol=atol,btol=btol
                                ,conlim=conlim,maxiter=maxiter);

    return V * Diagonal(1 ./ D) * x , ch , B
end

# LSRN 以非零向量作为初始猜测
function LSRN_lsqr!(A,b;rtol=1e-15,atol=1e-6,btol=1e-6,damp=0.0,conlim=1e8
                    ,maxiter=100000,gamma=3)
    
    # 生成高斯矩阵S，计算A_ = S * A 
    m,n = size(A);
    s = gamma * n;
    S = randn(s,m);
    A_ = S * A;

    # 计算A_的SVD，生成预处理矩阵B
    U_, D_, V_ = LinearAlgebra.svd(A_);
    Index_r = findall(x -> x > rtol, D_);
    U = U_[:,Index_r]
    D = D_[Index_r];
    V = V_[:, Index_r];
    B  = A * V * Diagonal(1 ./ D);

    # 迭代求解预处理后的问题
    x_initial = U'*S*b  # 以非零向量作为初始猜测
    x,ch= IterativeSolvers.lsqr!(x_initial,B, b;damp=damp,log=true,atol=atol,btol=btol
                                ,conlim=conlim,maxiter=maxiter);

    return V * Diagonal(1 ./ D) * x , ch , B
end

# CountSketch变换的实现，后续CountSketch_fast_withoutb版本为优化后的实现
function CountSketch(A,s)
# 不显式构造CountSketch矩阵S
# 输入: A为输入矩阵，s为CountSketch的行数
# 输出: C为CountSketch变换后的矩阵SA
    m,n = size(A);
    C = zeros(s,n)
    D = sample([-1.0,1.0],m,replace=true);
    A = Diagonal(D) * A;

    for i = 1:m
        j = sample(1:s);
        C[j,:] += A[i,:];
    end

    return C
end

# CountSketch变换的实现，后续CountSketch_fast版本为优化后的实现
function CountSketch(A,b,s)
# 不显式构造CountSketch矩阵S
# 输入: A为输入矩阵，s为CountSketch的行数,b为右端项向量
# 输出: C为CountSketch变换后的矩阵SA和右端项向量Sb

    m , n = size(A);
    C = zeros(s,n)
    B = zeros(s)
    D = sample([-1.0,1.0],m,replace=true);
    A = D .* A;
    b = D .* b;
    j = sample(1:s,m,replace=true);

    for i = 1:m
        idx = j[i]
        C[idx,:] += A[i,:];
        B[idx] += b[i];
    end

    return C, B
end

# 多线程版本，需要额外设置julia的线程数
#function CountSketch_fast(A, b, s)
#    m, n = size(A)
#    T = promote_type(eltype(A), eltype(b))
#    C = zeros(T, s, n)
#    B = zeros(T, s)
#
#    # 每个线程用本地累加器，最后归并
#    nthreads = Threads.nthreads()
#    C_local = [zeros(T, s, n) for _ in 1:nthreads]
#    B_local = [zeros(T, s) for _ in 1:nthreads]
#
#    @threads for i in 1:m
#        tid = threadid() - 1
#        d = rand(Bool) ? one(T) : -one(T)
#        idx = rand(1:s)
#        B_local[tid][idx] += d * b[i]
#        for k in 1:n
#            C_local[tid][idx, k] += d * A[i, k]
#        end
#    end
#
#    # 归并各线程结果
#    for t in 1:nthreads
#        C .+= C_local[t]
#        B .+= B_local[t]
#    end
#    return C, B
#end


# CSSVDP_LSQR初始猜测选取零向量，后续CSSVDP_LSQR_opt版本为优化后的实现
function CSSVDP_lsqr(A,b;rtol=1e-15,atol=1e-6,btol=1e-6,damp=0.0,conlim=1e8
                     ,maxiter=100000,gamma=3)
# 输入: A为输入矩阵，b为右端项向量
# 输出：最小二乘解x，迭代信息ch，预处理矩阵AP

    # 进行CountSketch变换
    _ , n = size(A);
    s = round(Int64,gamma * n);
    C = CountSketch(A,s);

    # 计算C的SVD，生成预处理矩阵AP
    _ , D_ , V_ = LinearAlgebra.svd(C);
    Index_r = findall(x -> x > rtol, D_ ./ maximum(D_));
    D = D_[Index_r];
    V = V_[:, Index_r];
    AP  = A * V * Diagonal(1 ./ D);

    # 迭代求解预处理后的问题
    x , ch = IterativeSolvers.lsqr(AP, b;damp=damp,log=true,atol=atol,btol=btol
                                   ,conlim=conlim,maxiter=maxiter);

    return V * Diagonal(1 ./ D) * x , ch , AP
end

# CSSVDP_LSQR初始猜测选取非零向量，后续CSSVDP_LSQR_opt!版本为优化后的实现
function CSSVDP_lsqr!(A,b;rtol=1e-15,atol=1e-6,btol=1e-6,damp=0.0,conlim=1e8
                      ,maxiter=100000,gamma=3)
# 输入: A为输入矩阵，b为右端项向量
# 输出：最小二乘解x，迭代信息ch，预处理矩阵AP

    # 进行CountSketch变换
    m,n = size(A);
    s = round(Int64,gamma * n);
    C ,B = CountSketch(A,b,s);

    # 计算C的SVD，生成预处理矩阵AP
    U_, D_, V_ = LinearAlgebra.svd(C);
    Index_r = findall(x -> x > rtol, D_ ./ maximum(D_));
    U = U_[:, Index_r];
    D = D_[Index_r];
    V = V_[:, Index_r];
    AP  = (A * V) .* (1 ./ D)';

    # 迭代求解预处理后的问题
    x_initial = U'*B  # 非零初始猜测
    x,ch= IterativeSolvers.lsqr!(x_initial,AP, b;damp=damp,log=true,atol=atol,btol=btol
                                ,conlim=conlim,maxiter=maxiter);
    sol = V * (x ./ D);

    return sol , ch , AP
end

# 使用CountSketch，仅更改初始猜测，不进行预处理的LSQR
function _lsqr!(A,b;rtol=1e-15,atol=1e-6,btol=1e-6,damp=0.0
                ,conlim=1e8,maxiter=100000,gamma=3)
    
    m,n = size(A);
    s = gamma * n;
    C ,B = CountSketch(A,b,s);

    U_, D_, V_ = LinearAlgebra.svd(C);
    Index_r = findall(x -> x > rtol, D_ ./ maximum(D_));
    U = U_[:, Index_r];
    D = D_[Index_r];
    V = V_[:, Index_r];

    x_initial = V*Diagonal(1 ./ D)*U'*B
    x,ch= IterativeSolvers.lsqr!(x_initial,A, b;damp=damp,log=true,atol=atol,btol=btol
                                ,conlim=conlim,maxiter=maxiter);

    return x , ch 
end

# 使用高斯矩阵，仅更改初始猜测，不进行预处理的LSQR
function g_lsqr!(A,b;rtol=1e-15,atol=1e-6,btol=1e-6,damp=0.0
                ,conlim=1e8,maxiter=100000,gamma=3)

    m,n = size(A);
    s = gamma * n;
    S = randn(s,m);
    A_ = S * A;

    U_, D_, V_ = LinearAlgebra.svd(A_);
    Index_r = findall(x -> x > rtol, D_ ./ maximum(D_));
    U = U_[:, Index_r];
    D = D_[Index_r];
    V = V_[:, Index_r];
    
    x_initial = V*Diagonal(1 ./ D)*U'*S*b
    x,ch= IterativeSolvers.lsqr!(x_initial,A, b;damp=damp,log=true,atol=atol,btol=btol
                                ,conlim=conlim,maxiter=maxiter);

    return x , ch 
end

# 将用于迭代的算法更改为LSMR，其他部分与CSSVDP_LSQR相同
function CSSVDP_lsmr(A,b;tol=1e-15,atol=1e-6,btol=1e-6,rtol=1e-6,etol=1e-6,lambda=0.0
                    ,conlim=1e8,maxiter=100000,gamma=3)

    _,n = size(A);
    s = gamma * n;
    C = CountSketch(A,s);

    _, D_, V_ = LinearAlgebra.svd(C);
    Index_r = findall(x -> x > rtol, D_ ./ maximum(D_));
    D = D_[Index_r];
    V = V_[:, Index_r];
    AP  = A * V * Diagonal(1 ./ D);

    x,ch= Krylov.lsmr(AP, b;λ=lambda,history=true,atol=atol,btol=btol
                     ,etol=etol,rtol=rtol,axtol=0.0,conlim=conlim,itmax=maxiter-1);

    return V * Diagonal(1 ./ D) * x , ch , AP
end

# 将用于迭代的算法更改为CGLS，其他部分与CSSVDP_LSQR相同
function CSSVDP_cgls(A,b;tol=1e-15,atol=1e-6,rtol=1e-6,lambda=0.0,maxiter=100000,gamma=3)

    _,n = size(A);
    s = gamma * n;
    C = CountSketch(A,s);

    _, D_, V_ = LinearAlgebra.svd(C);
    Index_r = findall(x -> x > rtol, D_ ./ maximum(D_));
    D = D_[Index_r];
    V = V_[:, Index_r];
    AP  = A * V * Diagonal(1 ./ D);
    x,ch= Krylov.cgls(AP, b;λ=lambda, history=true,atol=atol,rtol=rtol,itmax=maxiter-1);
    
    return V * Diagonal(1 ./ D) * x , ch , AP
end

# 用高斯矩阵实现随机SVD
function Randomsvd_Guass(X, y ,k)
    # 1. 生成随机采样矩阵
    _, n = size(X)
    Φ = rand(n, k)
    
    # 2. 计算采样矩阵 Y = X * Ω
    Y = X * Φ
    
    # 3. 对 Y 进行 QR 分解，得到正交基 Q
    Q, R = LinearAlgebra.qr(Y)
    Qm = Matrix(Q)
    
    # 4. 将原矩阵投影到低维空间：B = Q' * X
    B = Qm' * X
    
    # 5. 对这个小得多的矩阵 B 进行精确 SVD
    Uhat, S, V =  LinearAlgebra.svd(B)
    
    # 6. 将左奇异向量变换回原空间
    U = Qm * Uhat

    return  V*Diagonal(1.0 ./ S)*U'*y
end


function condition(A)
    _,S,_ = LinearAlgebra.svd(A)
    return maximum(S) / minimum(S)
end


function CountSketch_fast(A, b, s)
    m, n = size(A)
    T = promote_type(eltype(A), eltype(b))
    C = zeros(T, s, n)
    B = zeros(T, s)

    @inbounds for i in 1:m
        d = rand(Bool) ? one(T) : -one(T)
        idx = rand(1:s)

        B[idx] += d * b[i]
        for k in 1:n
            C[idx, k] += d * A[i, k]
        end
    end
    return C, B
end

function CountSketch_fast_withoutb(A,  s)
    m, n = size(A)
    T = promote_type(eltype(A))
    C = zeros(T, s, n)
    @inbounds for i in 1:m
        d = rand(Bool) ? one(T) : -one(T)
        idx = rand(1:s)
        for k in 1:n
            C[idx, k] += d * A[i, k]
        end
    end
    return C
end

function CSSVDP_lsqr_opt!(A, b; rtol=1e-15, atol=1e-6, btol=1e-6,
    damp=0.0, conlim=1e8, maxiter=100000, gamma=3)

    _, n = size(A)
    s = round(Int, gamma * n)

    println("Countsketch begin")
    @time C, B = CountSketch_fast(A, b, s)
    println("Countsketch end")

    println("SVD begin")
    @time U_, D_, V_ = LinearAlgebra.svd(C)
    println("SVD end")

    idx = findall(>(rtol), D_ ./ maximum(D_))
    U = U_[:, idx]
    D = D_[idx]
    V = V_[:, idx]

    println("begin AP ")
    @time AP = V .* permutedims(1.0 ./ D)
    @time AP = A * AP
    println("end AP")

    x_initial = U' * B

    println("LSQR begin")
    @time x, ch = IterativeSolvers.lsqr!(x_initial, AP, b;
        damp=damp, log=true, atol=atol, btol=btol,
        conlim=conlim, maxiter=maxiter)
    println("LSQR end")

    sol = V * (x ./ D)
    return sol, ch, AP
end


function CSSVDP_lsqr_opt(A, b; rtol=1e-15, atol=1e-6, btol=1e-6,
    damp=0.0, conlim=1e8, maxiter=100000, gamma=3)

    _, n = size(A)
    s = round(Int, gamma * n)

    C = CountSketch_fast_withoutb(A, s)

    _, D_, V_ = svd(C)

    idx = findall(>(rtol), D_ ./ maximum(D_))
    #U = U_[:, idx]
    D = D_[idx]
    V = V_[:, idx]

    AV = A * V
    invD = 1.0 ./ D
    AP = AV .* permutedims(invD)

    x, ch = IterativeSolvers.lsqr(AP, b;
        damp=damp, log=true, atol=atol, btol=btol,
        conlim=conlim, maxiter=maxiter)

    sol = V * (x ./ D)
    return sol, ch, AP
end

# 不显式构造AP版本
function CSSVD_Plsqr_opt!(A, b; rtol=1e-15, atol=1e-6, btol=1e-6,
    damp=0.0, conlim=1e8, maxiter=100000, gamma=3)

    _, n = size(A)
    s = round(Int, gamma * n)

    C, B = CountSketch_fast(A, b, s)

    U_, D_, V_ = svd(C)

    idx = findall(>(rtol), D_ ./ maximum(D_))
    U = U_[:, idx]
    D = D_[idx]
    V = V_[:, idx]

    x_initial = U' * B
    x, ch = IterativeSolvers.lsqr!(x_initial, U, B;
        damp=damp, log=true, atol=atol, btol=btol,
        conlim=conlim, maxiter=maxiter)

    sol = Diagonal(D) * V' \ x;
    return sol, ch
end
