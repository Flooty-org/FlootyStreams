using Test
using FlootyStreams
using FlootyAbstract

@testset "Ollama speech" begin
    p = OllamaProvider()
    has_phonon = supports_speech(p, "phonon:latest")

    @testset "capability detection" begin
        if has_phonon
            @test has_phonon
        else
            @info "phonon:latest is not installed; skipping speech capability checks"
        end
        @test !supports_speech(p, "definitely-not-a-model")
    end

    @testset "voices" begin
        if has_phonon
            v = speech_voices(p, "phonon:latest")
            @test "default" in v
        end
        @test isempty(speech_voices(p, "llama3"))
    end

    @testset "argument validation" begin
        @test_throws ArgumentError speech(p, "")
        @test_throws ArgumentError speech(p, "x"; format=:mp3)
        @test_throws ArgumentError speech(p, repeat("a", 5000))
    end
end
