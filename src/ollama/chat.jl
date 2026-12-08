using HTTP
using JSON

# Helper function to handle HTTP requests
function _request_headers(provider::OllamaProvider)
    headers = ["Content-Type" => "application/json"]
    key = provider.api_key
    key === nothing || push!(headers, "Authorization" => "Bearer $(key)")
    return headers
end

function _request(provider::OllamaProvider, method::String, endpoint::String, body=nothing; stream::Bool=false)
    url = string(provider.baseURL, endpoint)
    headers = _request_headers(provider)
    
    try
        if stream
            return Channel(Inf) do channel
                # readtimeout: a stream that stops sending must FAIL instead of
                # blocking the caller forever (the app's agent loop hangs on it).
                HTTP.open(method, url, headers=headers,
                          readtimeout=provider.timeout) do jsonstream
                    write(jsonstream, JSON.json(body; omit_null = true))
                    closewrite(jsonstream)
                    startread(jsonstream)
                    # Ollama streams newline-delimited JSON. `readavailable`
                    # returns arbitrary byte boundaries, so buffer until a
                    # complete line is available instead of parsing each read.
                    pending = UInt8[]
                    done = false
                    parse_line(s::AbstractString) = begin
                        s = strip(String(s))
                        startswith(s, "data:") && (s = strip(s[6:end]))
                        (isempty(s) || s == "[DONE]") && return nothing
                        try
                            obj = JSON.parse(s; dicttype = Dict{String,Any})
                            return obj isa AbstractDict ? obj : nothing
                        catch err
                            @debug "ollama stream: skipping non-JSON line" line = s exception = err
                            return nothing
                        end
                    end
                    while !eof(jsonstream) && !done
                        chunk = try
                            readavailable(jsonstream)
                        catch err
                            err isa EOFError && break
                            rethrow()
                        end
                        append!(pending, chunk)
                        while !done
                            idx = findfirst(==(UInt8('\n')), pending)
                            idx === nothing && break
                            line = String(pending[1:(idx - 1)])
                            deleteat!(pending, 1:idx)
                            c = parse_line(line)
                            c === nothing && continue
                            put!(channel, c)
                            done = get(c, "done", false) === true
                        end
                    end
                    if !done
                        c = parse_line(String(pending))
                        c === nothing || put!(channel, c)
                    end
                end
            end
        end
        response = if !isnothing(body)
            HTTP.request(method, url, headers, JSON.json(body; omit_null = true); readtimeout=provider.timeout)
        else
            HTTP.request(method, url, headers; readtimeout=provider.timeout)
        end
        return JSON.parse(String(response.body); dicttype = Dict{String,Any})
    catch e
        if e isa HTTP.StatusError
            throw(OllamaError(String(e.response.body), e.status))
        else
            rethrow(e)
        end
    end
end

function generate(provider::OllamaProvider, prompt::String,
                 model::String,
                 system::Union{String, Nothing}=nothing,
                 template::Union{String, Nothing}=nothing,
                 options::Dict{String, Any}=Dict{String, Any}(),
                 stream::Bool=false,
                 format::Union{OrderedDict, Nothing}=nothing)

    request = GenerateRequest(
        model=model,
        prompt=prompt,
        system=system,
        template=template,
        options=options,
        stream=stream,
        format=format
    )

    if stream
        response = _request(provider, "POST", "/api/generate", request, stream=true)
        return Channel{Any}(Inf) do ch
            for i in response
                put!(ch, JSON.parse(JSON.json(i), GenerateResponse))  # Use synchronous put! instead of @async
            end
        end
    else
        response = _request(provider, "POST", "/api/generate", request)
        return GenerateResponse(; response...)
    end
end

function chat(provider::OllamaProvider, messages::Vector{OllamaMessage},
              model::String,
              stream::Bool=false,
              format::Union{Nothing, String, OrderedDict}=nothing,
              options::Union{Nothing, Dict{String,Any}}=nothing,
              tools::Union{Vector{OllamaTool}, Nothing}=nothing
)
    request = ChatRequest(
        model=model,
        messages=messages,
        stream=stream,
        format=format,
        options=options,
        tools=tools
    )

    if stream
        response = _request(provider, "POST", "/api/chat", request, stream=true)
        return Channel{ChatResponse}(Inf) do ch
            for i in response
                put!(ch, JSON.parse(JSON.json(i), ChatResponse))  # Use synchronous put! instead of @async
            end
        end
    else
        response_data = _request(provider, "POST", "/api/chat", request)
        return JSON.parse(JSON.json(response_data), ChatResponse)
    end
end

function embed(provider::OllamaProvider, text::String,
              model::String,
              options::Union{Dict{String,Any}, Nothing}=nothing)

    request = EmbedRequest(
        model=model,
        input=text,
        options=options
    )

    response = _request(provider, "POST", "/api/embed", request)
    return response
end

function embed(provider::OllamaProvider, text::Vector{String}, model::String,  options::Union{Dict{String,Any}, Nothing}=nothing)
    request = EmbedRequest(
        model=model,
        input=text,
        options=options
    )
    response = _request(provider, "POST", "/api/embed", request)
    return response
end

function pull(provider::OllamaProvider, model::String; stream::Bool=false)
    if stream
        response = _request(provider, "POST", "/api/pull", Dict("name" => model), stream=true)
        return Channel(32) do channel
            for line in eachline(response.body)
                isempty(line) && continue
                status = JSON.parse(line; dicttype = Dict{String,Any})
                put!(channel, status)
                status.status == "success" && break
            end
        end
    else
        try
            return _request(provider, "POST", "/api/pull", Dict("name" => model))
        catch e
            rethrow(e)
        end
    end
end

function push(provider::OllamaProvider, model::String; stream::Bool = false)
    if stream
        response = _request(provider, "POST", "/api/push", Dict("name" => model), stream=true)
        return Channel(32) do channel
            for line in eachline(response.body)
                isempty(line) && continue
                status = JSON.parse(line; dicttype = Dict{String,Any})
                put!(channel, status)
                status.status == "success" && break
            end
        end
    else
        try
            return _request(provider, "POST", "/api/push", Dict("name" => model))
        catch e
            rethrow(e)
        end
    end
end

function create(provider::OllamaProvider, model::String;
                system::Union{String, Nothing}=nothing,
                template::Union{String, Nothing}=nothing,
                stream::Bool=false)

    request = CreateRequest(
        name=model,
        system=system,
        template = template,
    )

    if stream
        response = _request(provider, "POST", "/api/create", request, stream = true)
        return Channel(32) do channel
            for line in eachline(response.body)
                isempty(line) && continue
            status = JSON.parse(line; dicttype = Dict{String,Any})
                put!(channel, status)
                status.status == "success" && break
            end
        end
    else
        try
            return _request(provider, "POST", "/api/create", request)
        catch e
            rethrow(e)
        end
    end
end

function list(provider::OllamaProvider)
   try
        response_data = _request(provider, "GET", "/api/tags")
        return JSON.parse(JSON.json(response_data), FlootyBase.ListModelsResponse{Vector{OllamaModel}})
   catch e
        rethrow(e)
   end
end

function delete(provider::OllamaProvider, model::String)
    try
        return _request(provider, "DELETE", "/api/delete", Dict("name" => model))
    catch e
        rethrow(e)
    end
end

function copy(provider::OllamaProvider, source::String, destination::String)
   try
        return _request(provider, "POST", "/api/copy",
            Dict("source" => source, "destination" => destination))
   catch e
        rethrow(e)
   end
end

function show(provider::OllamaProvider, model::String)
    try
        return _request(provider, "POST", "/api/show", Dict("model" => model))
    catch e
        rethrow(e)
    end
end

function ps(provider::OllamaProvider)
    try
        return _request(provider, "GET", "/api/ps")
    catch e
        rethrow(e)
    end
end
