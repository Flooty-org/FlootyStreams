"""
    router/types.jl

Provider-level routing between a local model runtime (FlootyHub) and a P2P
transport (FlootyCompute). Gateway logic belongs here, not in the UI and not
in FlootyHub itself.
"""

mutable struct RouterProvider <: AbstractLLMProvider
    local_provider::Union{AbstractLLMProvider,Nothing}
    remote_provider::Union{FlootyComputeProvider,Nothing}
    local_prefix::String
    remote_prefix::String

    function RouterProvider(;
        local_provider::Union{AbstractLLMProvider,Nothing}=nothing,
        remote_provider::Union{FlootyComputeProvider,Nothing}=nothing,
        local_prefix::String="hub",
        remote_prefix::String="p2p"
    )
        new(local_provider, remote_provider, local_prefix, remote_prefix)
    end
end

@kwdef struct RouterModel <: AbstractModel
    name::String
    backend::Symbol = :local
    model::String = ""
    peer_id::Union{String,Nothing} = nothing
    original_provider::String = ""
end

StructTypes.StructType(::Type{RouterModel}) = StructTypes.Struct()
StructTypes.omitempties(::Type{RouterModel}) = (:peer_id,)

FlootyAbstract.model_name(m::RouterModel) = m.name
FlootyAbstract.model_provider(m::RouterModel) = :router

FlootyStreams.model_capabilities(m::RouterModel) = Symbol[]
FlootyStreams.has_capability(m::RouterModel, c::Symbol) = false
