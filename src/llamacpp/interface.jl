# llamacpp/interface.jl — provider factory for llama.cpp / FlootyHub.
FlootyAbstract.create_provider_instance(::Val{:llamacpp};
                                        config::Dict{Symbol,Any} = Dict{Symbol,Any}()) =
    LlamaCppProvider(baseURL = LLAMACPP_BASE_URL[])
