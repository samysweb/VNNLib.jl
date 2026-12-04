
SimpleABSTOLERANCE = 1e-6


function test_multi_input_multi_output()
    @info "Testing model with multiple inputs and outputs"
    model_path = joinpath(@__DIR__, "../../../resources/small_onnx_tests/add12_mul12.onnx")
    compare_model_file(model_path, T_input=Float64, T_input_onnx=Float32)
end

function test_acas()
    @info "Testing ACAS model (unnamed nodes)"
    model_path = joinpath(@__DIR__,"../../../resources/small_onnx_tests/ACASXU_run2a_1_1_batch_2000.onnx")
    compare_model_file(model_path, T_input=Float64, T_input_onnx=Float32)
end

function test_lhc()
    @info "Testing LHC model (integration test)"
    model_path = joinpath(@__DIR__, "../../../resources/small_onnx_tests/2_80-1-0.1.onnx")
    compare_model_file(model_path, T_input=Float64, T_input_onnx=Float32)
end


function test_individual_nodes()
    @info "Testing individual ONNX nodes"
    # Just walk through all the ONNX files in the directory and see if they can be parsed and execute correctly
    for file in readdir(joinpath(@__DIR__, "../../../resources/small_onnx_tests/individual_nodes"))
        @info "Testing individual node: $file"
        model_path = joinpath(@__DIR__, "../../../resources/small_onnx_tests/individual_nodes", file)
        
        try
            compare_model_file(model_path)
        catch e 
            @error "Test failed for file $file: $e"
            @test false
        end
    end
end


"""
Compare difference between parsed model and original onnx file.

Even if the operators are the same, we can incur floating point error when ONNXRuntime uses
different kernels than ours.
"""
function test_onnx_vs_parsed(model_path; T_input=Float64, T_input_onnx=Float32)
    double_precision = T_input == Float64
    old_precision = OXP.DOUBLE_PRECISION[]
    OXP.set_double_precision(double_precision)

    model = load_model(model_path)
    input_data = create_random_inputs(model, T=T_input)

    outputs_oxp = onnx_parser_forward(model, input_data)
    outputs_ox  = onnx_runtime_forward(model_path, input_data; T=T_input_onnx)

    max_diff_all = 0
    correct_all = true
    for on in keys(outputs_oxp)
        max_diff = maximum(abs.(outputs_ox[on] .- outputs_oxp[on]))
        max_diff_all = max(max_diff_all, max_diff)

        res = all(isapprox.(outputs_oxp[on],outputs_ox[on];atol=SimpleABSTOLERANCE,rtol=sqrt(eps(Float32))))
        correct_all = res & correct_all

        @test size(outputs_ox[on]) == size(outputs_oxp[on])

        if !res
            println(on, ": ", res)
            println("\tmax diff: ", max_diff)
        end
    end

    println("\tmaximum error onnx vs parsed: ", max_diff_all)
    
    OXP.set_double_precision(old_precision)
    @test correct_all
end


function test_full_networks(;T_input=Float64, T_input_onnx=Float32)
    subdir = T_input_onnx == Float64 ? "float64" : "float32"
    network_dir = joinpath(@__DIR__, "../../../resources/full_network_tests/", subdir)
    for file in readdir(network_dir)
        @info "Testing network $file"
        model_path = joinpath(network_dir, file)

        try
            test_onnx_vs_parsed(model_path; T_input=T_input, T_input_onnx=T_input_onnx)
        catch e 
            @error "Test failed for file $file: $e"
            @test false
        end
    end
end



@testset "OnnxParser.jl" verbose=true begin
    test_multi_input_multi_output()
    test_individual_nodes()
    test_acas()
    test_lhc()

    # test full networks with both float32 and float64 precision
    @info "Testing full networks with float32 precision for OnnxParser and ONNXRuntime"
    test_full_networks(T_input=Float32, T_input_onnx=Float32)

    @info "Testing full networks with float64 precision for OnnxParser and ONNXRuntime"
    test_full_networks(T_input=Float64, T_input_onnx=Float64)
end
