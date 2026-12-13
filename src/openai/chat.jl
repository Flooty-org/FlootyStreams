using HTTP
using JSON

const OpenAIHTTPProvider = Union{OpenAIProvider, OpenRouterProvider, LlamaCppProvider}

function _openai_headers(provider::OpenAIHTTPProvider;
                         client_id::Union{Nothing,AbstractString}=nothing)
    headers = [
        "Content-Type" => "application/json",
        "Authorization" => "Bearer $(provider.apiKey)"
    ]
    if client_id !== nothing && !isempty(client_id)
        push!(headers, "X-Flooty-Client-Id" => String(client_id))
    end
    if provider isa OpenRouterProvider
        isempty(provider.siteUrl) || push!(headers, "HTTP-Referer" => provider.siteUrl)
        isempty(provider.siteName) || push!(headers, "X-Title" => provider.siteName)
    end
    return headers
end

# Helper function to handle HTTP requests
function _request(provider::OpenAIHTTPProvider, method::String, endpoint::String, body=nothing;
                  stream::Bool=false, client_id::Union{Nothing,AbstractString}=nothing)
    url = string(provider.baseURL, endpoint)
    headers = _openai_headers(provider; client_id)
    
    try
        if stream
            return Channel(Inf) do channel
              # Shield HTTP connection tasks (incl. pool monitors) from the
              # caller's cancellation token: they inherit scoped values at
              # spawn, and a cancelled monitor dies as an unhandled task
              # error in HTTP.jl. Teardown is driven by the closer task
              # below (spawned outside the shield, token-aware): when the
              # token cancels or downstream closes this channel, it closes
              # the HTTP stream, which also interrupts a blocked readline
              # (e.g. while the Hub is still loading a model).
              req_token = Base.CANCEL_TOKEN[]
              stream_ref = Ref{Any}(nothing)
              @async begin
                  try
                      if req_token === nothing
                          while isopen(channel)
                              sleep(0.05)
                          end
                      else
                          Base.ScopedValues.with(Base.CANCEL_TOKEN => req_token) do
                              while isopen(channel)
                                  sleep(0.05)
                              end
                          end
                      end
                  catch err
                      err isa Base.CancellationRequest || rethrow()
                  finally
                      s = stream_ref[]
                      if s !== nothing
                          try
                              close(s)
                          catch
                          end
                      end
                  end
              end
              Base.ScopedValues.with(Base.CANCEL_TOKEN => nothing) do
                HTTP.open(method, url, headers=headers) do jsonstream
                    if body !== nothing
                        write(jsonstream, JSON.json(body; omit_null = true))
                    end
                    closewrite(jsonstream)
                    r = startread(jsonstream)
                    stream_ref[] = jsonstream
                    while !eof(jsonstream)
                        line = try
                            readline(jsonstream)
                        catch err
                            # A clean close after the last frame is normal, not an
                            # error; only genuine failures should propagate.
                            err isa EOFError && break
                            rethrow()
                        end
                        line = strip(line)
                        isempty(line) && continue
                        # SSE frames may be "data: {...}" (with or without the
                        # space) or, for some proxies, bare NDJSON lines.
                        data_str = startswith(line, "data:") ? strip(line[6:end]) : line
                        isempty(data_str) && continue
                        data_str == "[DONE]" && break
                        # Ignore non-JSON SSE fields (event:/id:/comments).
                        (startswith(data_str, "event:") || startswith(data_str, "id:") ||
                         startswith(data_str, ":")) && continue
                        data = try
                            JSON.parse(data_str; dicttype = Dict{String,Any})
                        catch e
                            @debug "openai stream: skipping non-JSON line" line = data_str exception = e
                            continue
                        end
                        # Must stay outside the parse try: a closed channel /
                        # cancellation here is how downstream teardown kills
                        # this HTTP stream (and thus Hub generation).
                        put!(channel, data)
                    end
                end
              end
            end
        end
        
        response = Base.ScopedValues.with(Base.CANCEL_TOKEN => nothing) do
            if body !== nothing
                HTTP.request(method, url, headers, JSON.json(body; omit_null = true); readtimeout=provider.timeout)
            else
                HTTP.request(method, url, headers; readtimeout=provider.timeout)
            end
        end
        return JSON.parse(String(response.body); dicttype = Dict{String,Any})
    catch e
        if e isa HTTP.StatusError
            error_body = String(e.response.body)
            try
                error_json = JSON.parse(error_body; dicttype = Dict{String,Any})
                raw_type = get(error_json, "error", Dict()) |> x -> get(x, "type", "unknown")
                raw_message = get(error_json, "error", Dict()) |> x -> get(x, "message", error_body)
                error_type = raw_type isa AbstractString ? String(raw_type) : "unknown"
                error_message = raw_message isa AbstractString ? String(raw_message) : error_body
                throw(OpenAIError(error_message, e.status, error_type))
            catch
                throw(OpenAIError(error_body, e.status, "unknown"))
            end
        else
            rethrow(e)
        end
    end
end

function chat(provider::OpenAIHTTPProvider, messages::Vector{OpenAIMessage},
              model::String,
              stream::Bool=false;
              temperature::Union{Float64, Nothing}=nothing,
              top_p::Union{Float64, Nothing}=nothing,
              max_tokens::Union{Int, Nothing}=nothing,
              tools::Union{Vector{OpenAITool}, Nothing}=nothing,
              tool_choice::Union{String, Nothing}=nothing,
              response_format::Union{Dict{String,Any}, Nothing}=nothing,
              client_id::Union{Nothing,AbstractString}=nothing,
              reasoning_effort::Union{Nothing,AbstractString}=nothing,
              kwargs...
)
    request = ChatCompletionRequest(
        model=model,
        messages=messages,
        stream=stream,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        tools=tools,
        tool_choice=tool_choice,
        response_format=response_format,
        reasoning_effort=reasoning_effort === nothing ? nothing : String(reasoning_effort)
    )

    if stream
        response = _request(provider, "POST", "/chat/completions", request;
                            stream=true, client_id)
        return Channel{ChatCompletionChunk}(Inf) do ch
            try
                for chunk in response
                    Base.@cancel_check
                    put!(ch, JSON.parse(JSON.json(chunk), ChatCompletionChunk))
                end
            catch err
                err isa Base.CancellationRequest || rethrow()
            finally
                # Closing the downstream channel must tear down the HTTP
                # stream, otherwise the upstream model keeps generating.
                close(response)
            end
        end
    else
        response_data = _request(provider, "POST", "/chat/completions", request;
                                 client_id)
        return JSON.parse(JSON.json(response_data), ChatCompletionResponse)
    end
end

function embed(provider::OpenAIHTTPProvider, text::String, model::String="text-embedding-3-small")
    request = EmbeddingRequest(
        model=model,
        input=text
    )
    response = _request(provider, "POST", "/embeddings", request)
    return JSON.parse(JSON.json(response), EmbeddingResponse)
end

function embed(provider::OpenAIHTTPProvider, texts::Vector{String}, model::String="text-embedding-3-small")
    request = EmbeddingRequest(
        model=model,
        input=texts
    )
    response = _request(provider, "POST", "/embeddings", request)
    return JSON.parse(JSON.json(response), EmbeddingResponse)
end

function list(provider::OpenAIHTTPProvider)
    try
        response_data = _request(provider, "GET", "/models")
        # Manually parse since external API doesn't have _type field
        default_owner = provider isa OpenRouterProvider ? "openrouter" : "openai"
        models = OpenAIModel[]
        for m in get(response_data, "data", [])
            id = get(m, "id", nothing)
            id === nothing && continue
            created = get(m, "created", 0)
            push!(models, OpenAIModel(
                String(id),
                String(something(get(m, "object", nothing), "model")),
                created isa Number ? Int(created) : 0,
                String(something(get(m, "owned_by", nothing), default_owner))
            ))
        end
        return models
    catch e
        rethrow(e)
    end
end

function retrieve_model(provider::OpenAIHTTPProvider, model::String)
    try
        response_data = _request(provider, "GET", "/models/$model")
        return JSON.parse(JSON.json(response_data), OpenAIModel)
    catch e
        rethrow(e)
    end
end
