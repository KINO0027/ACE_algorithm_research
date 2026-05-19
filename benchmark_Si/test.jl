using ExtXYZ,LinearAlgebra, ACEpotentials,ACEfit,Krylov,IterativeSolvers,Serialization

include("Solvers.jl")

# 加载数据集
train_dataset, test_dataset, _ = ACEpotentials.example_dataset("Zuo20_Si");
@show length(train_dataset);
@show length(test_dataset);

# 定义ACE模型
totaldegree = [ 25, 22, 18, 10 ] 
model = ace1_model(elements = [:Si,], order = length(totaldegree), totaldegree = totaldegree);
@show length_basis(model);


# 生成最小二乘问题
data = ACEpotentials.make_atoms_data(train_dataset, model;
    energy_key = "energy", force_key = "force", virial_key = "virial"
    ,weights = Dict("default"=>Dict("E"=>30.0, "F"=>1.0, "V"=>1.0)));
ACEpotentials.assess_dataset(
         data;
         energy_key = "energy", 
         force_key  = "forces", 
         virial_key = "virial")

A, Y, W = ACEfit.assemble(data, model);
    
P = ACEpotentials.algebraic_smoothness_prior(model; p = 4, wl = 2/3, wn = 1.0);
#P = ACEpotentials.exp_smoothness_prior(model; wn = 1.0, wl = 2/3);
#P =  ACEpotentials.gaussian_smoothness_prior(model; wl = 1/sqrt(2), wn = 1/sqrt(2));
Ap = Diagonal(W) * (A / P); 
Y = W .* Y;

# 输出系数矩阵的条件数和大小
#println("condition number of Ap: ", condition(Ap))
println("size of Ap: ", size(Ap))

# CSSVDP_LSQR
#BLAS.set_num_threads(32)
@time x_cssvdp_lsqr,ch_cssvdp_lsqr,C_lsqr = CSSVDP_lsqr_opt!(Ap,Y;rtol=1e-9,gamma=2,atol=1e-6,btol=1e-6,damp=0.0,conlim=1e8,maxiter=100);
coeffs = P \ x_cssvdp_lsqr;
ACEpotentials.Models.set_linear_parameters!(model, coeffs);
println("num of iterations: ", length(ch_cssvdp_lsqr[:resnorm]))
println("resnorm:", (norm(Ap * x_cssvdp_lsqr - Y)./norm(Y))^2)

@info("Train Errors ")
err_train=ACEpotentials.compute_errors(train_dataset, model)
@info("Test Errors ")
err_test=ACEpotentials.compute_errors(test_dataset, model)

# 打印MAE误差
println("Train MAE of E :",err_train["mae"]["set"]["E"]," eV/atom")
println("Train MAE of F :",err_train["mae"]["set"]["F"]," eV/Å")
println("Test MAE of E :",err_test["mae"]["set"]["E"]," eV/atom")
println("Test MAE of F :",err_test["mae"]["set"]["F"]," eV/Å")
println("condition(Ap):", condition(C_lsqr)) # CSSVDP-LSQR 算法额外输出内部预处理后矩阵的条件数