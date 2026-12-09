using Test
using FlootyStreams
using FlootyAbstract
using OrderedCollections
using HTTP

@testset "OpenRouter Provider" begin
    @testset "Provider Creation" begin
        provider = OpenRouterProvider()
        @test provider.baseURL == "https://openrouter.ai/api/v1"
        @test provider.apiKey == ""
        @test provider.timeout == 120
        @test provider.siteUrl == ""
        @test provider.siteName == ""

        provider2 = OpenRouterProvider(
            baseURL="https://openrouter.ai/api/v1/",
            apiKey="test-key",
            timeout=60,
            siteUrl="https://example.com",
            siteName="Flooty"
        )
        @test provider2.baseURL == "https://openrouter.ai/api/v1"
        @test provider2.apiKey == "test-key"
        @test provider2.timeout == 60
        @test provider2.siteUrl == "https://example.com"
        @test provider2.siteName == "Flooty"
    end

    @testset "Type Hierarchy" begin
        provider = OpenRouterProvider()
        @test provider isa FlootyAbstract.OpenAICompatibleProvider
        @test provider isa FlootyAbstract.AbstractLLMProvider
        @test FlootyAbstract.provider_name(provider) == :openrouter
    end

    @testset "Provider Instance Creation" begin
        config = Dict{Symbol,Any}(
            :baseURL => "https://openrouter.ai/api/v1",
            :apiKey => "sk-or-test",
            :timeout => 30,
            :siteUrl => "https://example.com",
            :siteName => "Flooty"
        )
        provider = FlootyAbstract.create_provider_instance(Val(:openrouter); config=config)
        @test provider isa OpenRouterProvider
        @test provider.baseURL == "https://openrouter.ai/api/v1"
        @test provider.apiKey == "sk-or-test"
        @test provider.timeout == 30
        @test provider.siteUrl == "https://example.com"
        @test provider.siteName == "Flooty"

        withenv("OPENROUTER_API_KEY" => "sk-or-env",
                "OPENROUTER_SITE_URL" => "",
                "OPENROUTER_SITE_NAME" => "") do
            envProvider = FlootyAbstract.create_provider_instance(Val(:openrouter))
            @test envProvider.apiKey == "sk-or-env"
        end

        explicit = FlootyAbstract.create_provider_instance(
            Val(:openrouter); config=Dict{Symbol,Any}(:apiKey => "sk-or-explicit"))
        @test explicit.apiKey == "sk-or-explicit"
    end

    @testset "Model Listing" begin
        handler = req -> begin
            HTTP.Response(200, """{"data":[
                {"id":"stealth/crouton-alpha"},
                {"id":"vendor/model","object":"model","created":123,"owned_by":"vendor"}
            ]}""")
        end
        server = HTTP.serve!(handler, "127.0.0.1", 0; listenany=true)
        try
            port = parse(Int, server.listener.hostport)
            provider = OpenRouterProvider(baseURL="http://127.0.0.1:$port",
                                          apiKey="test-key")
            models = FlootyStreams.list(provider)
            @test length(models) == 2
            @test models[1].id == "stealth/crouton-alpha"
            @test models[1].owned_by == "openrouter"
            @test models[2].id == "vendor/model"
            @test models[2].owned_by == "vendor"
            @test models[2].created == 123
        finally
            close(server)
        end
    end

    @testset "Messages and Tools" begin
        provider = OpenRouterProvider()
        msg = FlootyAbstract.create_message(provider, "user", "Hello")
        @test msg isa OpenAIMessage
        @test msg.role == "user"
        @test msg.content == "Hello"

        tool = FlootyStreams.OpenAITool(
            "function",
            FlootyStreams.OpenAIFunction("get_weather", "Get weather",
                                         OrderedDict{String,Any}())
        )
        built = FlootyAbstract.build_tool(tool, provider)
        @test built isa OpenAITool
        @test FlootyAbstract.tool_name(built) == "get_weather"
    end
end

println("All OpenRouter tests passed!")
