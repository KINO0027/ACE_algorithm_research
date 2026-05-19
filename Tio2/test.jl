using  ExtXYZ, Unitful, LinearAlgebra,ACEpotentials,ACEfit,
       Krylov,IterativeSolvers,Serialization

include("Solvers.jl")

# 读取数据集并按"generate_matrix.ipynb"中组装矩阵的规则划分训练集和测试集
dataset = ExtXYZ.load(joinpath(@__DIR__, "TiO2trainingset.xyz"));
train = vcat(dataset[1:5:end], dataset[2:5:end],dataset[3:5:end]);
println(length(train))
test = vcat(dataset[4:50:end], dataset[5:50:end]);
println(length(test))

datakeys = (:energy_key => "energy",
           :force_key => "forces",
           :virial_key => "_" )


# 选取总阶数
#totaldegree = [24,17,14,8] # 7292
#totaldegree = [23,17,13,7] #  5512
#totaldegree = [22,17,12,7] # 4378
totaldegree = [20, 15, 10, 5]    # 2340

Eref = Dict(:Ti => -1609.1351182958786, 
             :O => -434.97357935367666)


model = ace1_model(elements = [:Ti, :O], 
                 order = length(totaldegree), 
                 totaldegree = totaldegree, 
                 wL = 1.35, 
                 rcut = 6.2, 
                 Eref = Eref, 
                 )
@show length_basis(model)


# 生成最小二乘问题
data = ACEpotentials.make_atoms_data(train, model;
    energy_key = "energy", force_key = "forces", virial_key = "_",
    weights = Dict("default"=>Dict("E"=>100.0, "F"=>1.0, "V"=>1.0)));
    
ACEpotentials.assess_dataset(
         data;
         energy_key = "energy", 
         force_key  = "forces", 
         virial_key = "virial")

A, Y, W = ACEfit.assemble(data, model);

P = ACEpotentials.algebraic_smoothness_prior(model; p = 4, wl = 2/3, wn = 1.0);
#P = ACEpotentials.exp_smoothness_prior(model; wn = 1.0, wl = 2/3);
#P =  ACEpotentials.gaussian_smoothness_prior(model; wl = 1/sqrt(2), wn = 1/sqrt(2));
Ap = Diagonal(W) * (A / P)
Y = W .* Y

# 输出系数矩阵的条件数和大小
println("condition number of Ap: ", condition(Ap))
println("size of Ap: ", size(Ap))

# CSSVDP_LSQR
#BLAS.set_num_threads(32)
@time x_cssvdp_lsqr,ch_cssvdp_lsqr,C_lsqr = CSSVDP_lsqr_opt!(Ap,Y;rtol=1e-9,gamma=2,atol=1e-6,btol=1e-6,damp=0.0,conlim=1e8,maxiter=100);
coeffs = P \ x_cssvdp_lsqr;
ACEpotentials.Models.set_linear_parameters!(model, coeffs);
println("num of iterations: ", length(ch_cssvdp_lsqr[:resnorm]))
println("resnorm:", (norm(Ap * x_cssvdp_lsqr - Y)./norm(Y))^2)

# 计算训练集和测试集上的误差
@info("Train Errors ")
err_train=ACEpotentials.compute_errors(train, model;datakeys...)
@info("Test Errors ")
err_test=ACEpotentials.compute_errors(test, model;datakeys...)

# 打印MAE误差
println("Train MAE of E :",err_train["mae"]["set"]["E"]," eV/atom")
println("Train MAE of F :",err_train["mae"]["set"]["F"]," eV/Å")
println("Test MAE of E :",err_test["mae"]["set"]["E"]," eV/atom")
println("Test MAE of F :",err_test["mae"]["set"]["F"]," eV/Å")
println("condition(Ap):", condition(C_lsqr)) # CSSVDP-LSQR 算法额外输出内部预处理后矩阵的条件数