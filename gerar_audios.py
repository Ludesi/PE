import os
import re
import pyttsx3

PASTA_AUDIOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audios_base")
os.makedirs(PASTA_AUDIOS, exist_ok=True)


def _sanitizar_nome_arquivo(nome: str) -> str:
    limpo = re.sub(r"[^a-zA-Z0-9_-]", "_", (nome or "usuario").strip().lower())
    return limpo or "usuario"


def _criar_engine():
    engine = pyttsx3.init()
    engine.setProperty("rate", 170)
    engine.setProperty("volume", 1.0)
    for voz in engine.getProperty("voices"):
        nome_voz = (voz.name or "").lower()
        idiomas = "".join(str(i).lower() for i in (voz.languages or []))
        if (
            "pt" in idiomas
            or "brazil" in nome_voz
            or "portuguese" in nome_voz
            or "maria" in nome_voz
            or "daniel" in nome_voz
        ):
            engine.setProperty("voice", voz.id)
            break
    return engine


def gerar_wav(texto: str, caminho_arquivo: str) -> str:
    engine = _criar_engine()
    engine.save_to_file(texto, caminho_arquivo)
    engine.runAndWait()
    del engine
    return caminho_arquivo


def gerar_audios_fixos():
    """Gera os arquivos .wav de postura errada e ciclo concluído usando pyttsx3."""
    audios = {
        "postura_errada.wav": (
            "Voce esta se posicionando de maneira errada, dobre apenas seu joelho para abaixar"
        ),
        "ciclo_concluido.wav": (
            "Parabens, voce esta abaixando de maneira ergonomica e protejendo sua coluna"
        ),
    }

    for nome_arq, frase in audios.items():
        destino = os.path.join(PASTA_AUDIOS, nome_arq)
        gerar_wav(frase, destino)
        print(f"[OK] Gerado: {destino}")


def gerar_audio_boas_vindas_com_nome(nome_usuario: str) -> str:
    """Gera o .wav personalizado com o nome digitado no formulário."""
    nome_limpo = (nome_usuario or "").strip().title()
    frase = f"Bem vindo ao ergo {nome_limpo}, aprenda a pegar carga de maneira ergonomica comigo"
    slug = _sanitizar_nome_arquivo(nome_limpo)
    nome_arq = f"boas_vindas_{slug}.wav"
    destino = os.path.join(PASTA_AUDIOS, nome_arq)
    gerar_wav(frase, destino)
    return nome_arq


if __name__ == "__main__":
    gerar_audios_fixos()