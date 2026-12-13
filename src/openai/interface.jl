FlootyAbstract.role(msg::OpenAIMessage) = msg.role
FlootyAbstract.content(msg::OpenAIMessage) = msg.content isa String ? msg.content : nothing

FlootyAbstract.create_message(provider::OpenAIProvider, role::String, content::String; tool_name::Union{String,Nothing}=nothing, kwargs...) =
    OpenAIMessage(role=role, content=content)

FlootyAbstract.create_message(provider::OpenAIProvider, role::String, content::String, images::Vector{<:AbstractProviderObject}; kwargs...) =
    OpenAIMessage(role=role, content=content)

# New interface: create message with attachments (ImageAttachment, etc.)
# OpenAI uses vision models with base64 encoded images
function FlootyAbstract.create_message(provider::OpenAIProvider, role::String, content::String, attachments::Vector{<:AbstractAttachment}; kwargs...)
    content_items = AbstractProviderObject[]
    
    # Add text content first
    push!(content_items, OpenAITextContent(content))
    
    # Add image attachments
    for att in attachments
        if attachment_type(att) == :image
            # Read image and encode as base64 data URL
            img_data = read(attachment_path(att))
            base64_str = Base64.base64encode(img_data)
            mime = attachment_mime(att)
            data_url = "data:$mime;base64,$base64_str"
            push!(content_items, OpenAIImageContent(data_url))
        end
    end
    
    OpenAIMessage(role=role, content=content_items)
end

FlootyAbstract.create_image_data(provider::OpenAIProvider, path::String) = OpenAIImageContent("data:image/png;base64,$(Base64.base64encode(read(path)))")

FlootyAbstract.images(msg::OpenAIMessage) = nothing  # OpenAI uses content array, not separate images field
FlootyAbstract.tool_calls(msg::OpenAIMessage) = msg.tool_calls

# Create attachments from file paths
function FlootyAbstract.create_attachments(provider::OpenAIProvider, paths::Vector{String}, mime_types::Vector{String})
    # Return as a special attachment type that can be processed
    # We'll need a simple attachment struct here
    attachments = []
    for (path, mime) in zip(paths, mime_types)
        push!(attachments, OpenAIAttachment(path, mime))
    end
    return attachments
end

# Simple attachment struct for OpenAI
struct OpenAIAttachment <: AbstractAttachment
    path::String
    mime::String
end

FlootyAbstract.attachment_path(att::OpenAIAttachment) = att.path
FlootyAbstract.attachment_type(att::OpenAIAttachment) = :image
FlootyAbstract.attachment_mime(att::OpenAIAttachment) = att.mime

FlootyAbstract.create_provider_instance(::Val{:openai}; config::Dict{Symbol, Any} = Dict{Symbol, Any}()) = 
    OpenAIProvider(
        baseURL = get(config, :baseURL, "https://api.openai.com/v1"),
        apiKey = get(config, :apiKey, ""),
        timeout = get(config, :timeout, 120)
    )

FlootyAbstract.provider_name(provider::OpenAIProvider) = :openai

FlootyAbstract.list_provider_models(provider::OpenAIProvider) = list(provider)

function FlootyAbstract.list_provider_models(::Val{:openai}, config::Dict{Symbol,Any})
    baseURL = get(config, :baseURL, "https://api.openai.com/v1")
    apiKey = get(config, :apiKey, "")
    timeout = get(config, :timeout, 120)
    ttl = get(config, :cache_ttl, DEFAULT_CACHE_TTL)

    # Use cached model list if available
    cache_key = "openai:$(baseURL):$(length(apiKey))"
    cached, hit = get_cached_models(cache_key, ttl)
    if hit
        return cached
    end

    # Fetch fresh models
    provider = OpenAIProvider(; baseURL=baseURL, apiKey=apiKey, timeout=timeout)
    models = list(provider)

    cache_models(cache_key, models)
    return models
end

FlootyAbstract.create_embedder(provider::OpenAIProvider, model::String; kwargs...) =
    OpenAIEmbedder(provider, model)

function FlootyAbstract.create_stream(provider::OpenAIProvider, model::String, messages::Vector{<:AbstractMessage},
    stream::Bool=false;
    temperature::Union{Float64, Nothing}=nothing,
    tools::Union{Vector{<:AbstractTool}, Nothing}=nothing,
    tool_choice::Union{String, Nothing}=nothing,
    kwargs...
)
    # Convert AbstractMessage to OpenAIMessage
    openai_messages = OpenAIMessage[]
    for m in messages
        if m isa OpenAIMessage
            push!(openai_messages, m)
        else
            content_val = FlootyAbstract.content(m)
            push!(openai_messages, OpenAIMessage(role=role(m), content=content_val))
        end
    end
    
    # Convert tools to OpenAITool
    openai_tools = if tools === nothing
        nothing
    else
        map(t -> FlootyAbstract.build_tool(t, provider), tools)
    end
    
    chat(provider, openai_messages, model, stream; 
         temperature=temperature, tools=openai_tools, tool_choice=tool_choice, kwargs...)
end

function FlootyAbstract.chat_stream(provider::OpenAIProvider, model::String, messages::Vector{<:AbstractMessage},
    stream::Bool=false;
    temperature::Union{Float64, Nothing}=nothing,
    tools::Union{Vector{<:AbstractTool}, Nothing}=nothing,
    tool_choice::Union{String, Nothing}=nothing,
    kwargs...
)
    # Convert AbstractMessage to OpenAIMessage
    openai_messages = OpenAIMessage[]
    for m in messages
        if m isa OpenAIMessage
            push!(openai_messages, m)
        else
            content_val = FlootyAbstract.content(m)
            push!(openai_messages, OpenAIMessage(role=role(m), content=content_val))
        end
    end
    
    # Convert tools to OpenAITool using build_tool
    openai_tools = if tools === nothing
        nothing
    else
        map(t -> FlootyAbstract.build_tool(t, provider), tools)
    end
    
    chat(provider, openai_messages, model, stream; 
         temperature=temperature, tools=openai_tools, tool_choice=tool_choice, kwargs...)
end

# Additional helper function to create a vision-capable message with images
function create_vision_message(provider::OpenAIProvider, text::String, image_urls::Vector{String})
    content_items = AbstractProviderObject[]
    push!(content_items, OpenAITextContent(text))
    for url in image_urls
        push!(content_items, OpenAIImageContent(url))
    end
    OpenAIMessage(role="user", content=content_items)
end

# Helper to create a tool response message
function create_tool_response_message(provider::OpenAIProvider, tool_call_id::String, content::String)
    OpenAIMessage(
        role="tool",
        content=content,
        tool_call_id=tool_call_id
    )
end


# ─── Ollama-shaped bridge for RouterProvider ───────────────────────────
# RouterProvider accepts OllamaMessage vectors (the wire shape used by
# FlootyCore/Flooty). OpenAIProvider expects OpenAIMessage. Convert at the
# boundary and return Ollama-shaped ChatResponse values so Core can treat Hub
# and Compute backends uniformly.


function _openai_message_from_ollama(msg::OllamaMessage)
    calls = OpenAIToolCall[]
    if msg.tool_calls !== nothing
        for call in msg.tool_calls
            args = call.function_.arguments
            args_json = args isa AbstractString ? String(args) : JSON.json(args)
            fn = OpenAIFunction(String(call.function_.name), nothing, nothing, args_json)
            push!(calls, OpenAIToolCall(
                call.id === nothing ? "" : String(call.id), "function", fn))
        end
    end
    return OpenAIMessage(
        role = String(msg.role),
        content = msg.content isa String ? msg.content : nothing,
        reasoning_content = msg.thinking,
        tool_calls = isempty(calls) ? nothing : calls,
    )
end

function _ollama_message_from_openai(msg::OpenAIMessage)
    calls = OllamaToolCall[]
    if msg.tool_calls !== nothing
        for call in msg.tool_calls
            args = call.function_.arguments
            if args isa AbstractString
                args = try JSON.parse(args; dicttype = Dict{String,Any}) catch _ Dict{String,Any}() end
            end
            args_dict = args isa AbstractDict ?
                Dict{String,Any}(String(k) => v for (k, v) in pairs(args)) : Dict{String,Any}()
            push!(calls, OllamaToolCall(
                OllamaToolCallFunction(String(call.function_.name), args_dict),
                call.id === nothing ? nothing : String(call.id)))
        end
    end
    return OllamaMessage(
        role = String(msg.role),
        content = msg.content isa String ? msg.content : nothing,
        thinking = msg.reasoning_content,
        tool_calls = isempty(calls) ? nothing : calls,
    )
end

function _ollama_response_from_openai(resp::ChatCompletionResponse, model::AbstractString)
    isempty(resp.choices) && error("ChatCompletionResponse has no choices")
    choice = first(resp.choices)
    msg = choice.message === nothing ? OllamaMessage(role = "assistant", content = "") :
          _ollama_message_from_openai(choice.message)
    usage = resp.usage
    return ChatResponse(
        msg,
        String(resp.model),
        "",
        true,
        choice.finish_reason,
        nothing, nothing,
        usage === nothing ? nothing : usage.prompt_tokens,
        usage === nothing ? nothing : usage.completion_tokens,
        nothing,
    )
end

function _ollama_response_from_openai(chunk::ChatCompletionChunk, model::AbstractString)
    isempty(chunk.choices) && return ChatResponse(
        OllamaMessage(role = "assistant", content = ""), String(model), "", false,
        nothing, nothing, nothing, nothing, nothing, nothing)
    choice = first(chunk.choices)
    delta = choice.delta
    content = (delta === nothing || delta.content === nothing) ? "" : String(delta.content)
    think = ""
    calls = OpenAIToolCall[]
    if delta !== nothing
        for v in (delta.reasoning_content, delta.reasoning, delta.thinking)
            v === nothing || (think *= String(v))
        end
        # Tool calls are part of the provider wire format. The bridge must
        # carry them into the Ollama-shaped message or the API layer re-emits
        # an empty `tool_calls` list.
        delta.tool_calls === nothing || append!(calls, delta.tool_calls)
    end
    msg = _ollama_message_from_openai(OpenAIMessage(
        role = "assistant",
        content = content,
        reasoning_content = isempty(think) ? nothing : think,
        tool_calls = isempty(calls) ? nothing : calls))
    # A terminal chunk must be marked done so the API layer can emit the
    # required finish_reason (tool_calls when calls are present).
    done = choice.finish_reason !== nothing
    usage = chunk.usage
    return ChatResponse(
        msg, String(model), "", done, choice.finish_reason,
        nothing, nothing,
        usage === nothing ? nothing : usage.prompt_tokens,
        usage === nothing ? nothing : usage.completion_tokens,
        nothing)
end

function _with_tool_calls(resp::ChatResponse, calls::Union{Vector{OllamaToolCall},Nothing})
    msg = resp.message
    return ChatResponse(
        OllamaMessage(role = msg.role, content = msg.content, thinking = msg.thinking,
                      images = msg.images, tool_calls = calls === nothing ? nothing :
                                               Base.copy(calls),
                      tool_name = msg.tool_name, tool_call_id = msg.tool_call_id),
        resp.model, resp.created_at, resp.done, resp.finish_reason, resp.total_duration,
        resp.load_duration, resp.prompt_eval_count, resp.eval_count, resp.eval_duration)
end

function FlootyStreams.chat(provider::OpenAIHTTPProvider,
                            messages::Vector{OllamaMessage},
                            model::String,
                            stream::Bool = false,
                            format::Union{Nothing,String,OrderedDict} = nothing,
                            options::Union{Nothing,Dict{String,Any}} = nothing,
                            tools::Union{Vector{OllamaTool},Nothing} = nothing)
    openai_messages = OpenAIMessage[_openai_message_from_ollama(m) for m in messages]
    openai_tools = tools === nothing ? nothing :
        [FlootyAbstract.build_tool(t, provider) for t in tools]
    kwargs = NamedTuple()
    client_id = nothing
    if options !== nothing
        # Client identity is transport metadata, not a model option. Remove it
        # so downstream generation kwargs stay clean, and send it as a header.
        client_id = get(options, "flooty_client_id", nothing)
        client_id === nothing || (client_id = String(client_id))
        if haskey(options, "temperature")
            kwargs = merge(kwargs, (temperature = Float64(options["temperature"]),))
        end
        max_tokens = get(options, "num_predict", get(options, "max_tokens", nothing))
        if max_tokens !== nothing
            kwargs = merge(kwargs, (max_tokens = Int(max_tokens),))
        end
        effort = get(options, "reasoning_effort", nothing)
        effort === nothing || (kwargs = merge(kwargs, (reasoning_effort = String(effort),)))
    end
    if format == "json" || format isa AbstractDict
        response_format = format isa AbstractDict ? Dict{String,Any}(format) :
                          Dict{String,Any}("type" => "json_object")
        kwargs = merge(kwargs, (response_format = response_format,))
    end
    result = chat(provider, openai_messages, String(model), stream;
                  tools = openai_tools, client_id, kwargs...)
    if stream
        return Channel{ChatResponse}(Inf) do ch
            pending_calls = OllamaToolCall[]
            emitted_done = false
            try
            for chunk in result
                Base.@cancel_check
                resp = _ollama_response_from_openai(chunk, model)
                if resp.message.tool_calls !== nothing
                    append!(pending_calls, resp.message.tool_calls)
                    if !resp.done
                        # Defer emission to the terminal frame so each call is
                        # delivered exactly once and finish_reason is correct.
                        resp = _with_tool_calls(resp, nothing)
                    end
                elseif resp.done && !isempty(pending_calls)
                    resp = _with_tool_calls(resp, pending_calls)
                end
                emitted_done |= resp.done
                put!(ch, resp)
            end
            if !isempty(pending_calls) && !emitted_done
                put!(ch, _with_tool_calls(
                    ChatResponse(OllamaMessage(role = "assistant", content = ""),
                                 String(model), "", true, nothing, nothing, nothing,
                                 nothing, nothing), pending_calls))
            end
            catch err
                err isa Base.CancellationRequest || rethrow()
            finally
                close(result)
            end
        end
    end
    return _ollama_response_from_openai(result, model)
end

# ─── SystemOne (decision) over an OpenAI-compatible Hub ──────────────────────
# The Hub (FlootyHub) implements /v1/systemone for decision-class models. The
# OpenAI-compatible baseURL ends in /v1, so the endpoint is <baseURL>/systemone.
function systemone(provider::OpenAIHTTPProvider, request::SystemOneRequest)
    url = string(provider.baseURL, "/systemone")
    resp = HTTP.post(url, _openai_headers(provider),
                     JSON.json(request; omit_null = true);
                     readtimeout = provider.timeout * 1000, retry = false)
    return _parse_systemone_response(JSON.parse(String(resp.body);
                                               dicttype = Dict{String,Any}))
end

systemone(provider::OpenAIHTTPProvider, model::String, state, questions;
          images = nothing, keep_alive = nothing) =
    systemone(provider, SystemOneRequest(; model = model, state = state,
                                         questions = questions, images = images,
                                         keep_alive = keep_alive))
