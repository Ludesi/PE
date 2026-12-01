import json
import queue
import re
import threading
import time
import unicodedata

import numpy as np
import pyttsx3
from vosk import KaldiRecognizer, Model


def _normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", texto.lower())
    texto = "".join(ch for ch in texto if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9\s]", " ", texto).strip()


class AssistenteVozOffline:
    def __init__(
        self,
        nome_bot: str = "ergo",
        model_path: str = "model-pt",
        limite_agachamentos: int = 5,
        samplerate: int = 16000,
        on_falar=None,
    ):
        self.on_falar = on_falar
        self.nome_bot = _normalizar(nome_bot)
        self.model_path = model_path
        self.limite_agachamentos = limite_agachamentos
        self.samplerate = samplerate

        # Estados: AGUARDANDO_WAKE | AGUARDANDO_NOME | MONITORANDO
        self.estado = "AGUARDANDO_WAKE"
        self.nome_usuario = None

        self._lock = threading.Lock()
        self._fala_queue = queue.Queue()
        self._falando = False
        self._rodando = False
        self._ultimo_aviso_postura = 0.0
        self._ultimo_aviso_limite = False

        self._model = None
        self._recognizer = None
        self._carregar_modelo_vosk()

        self._tts_thread = threading.Thread(target=self._loop_tts, daemon=True)

    def _carregar_modelo_vosk(self):
        try:
            self._model = Model(self.model_path)
            self._recognizer = KaldiRecognizer(self._model, self.samplerate)
            print(f"[VOZ OFFLINE] Modelo Vosk carregado de '{self.model_path}'.")
        except Exception as e:
            print(f"[ERRO VOSK]: Não foi possível carregar o modelo em '{self.model_path}': {e}")
            self._model = None
            self._recognizer = None

    def iniciar(self):
        if self._rodando:
            return
        self._rodando = True
        self._tts_thread.start()
        print(f"[VOZ OFFLINE] Pronto para receber áudio do navegador. Diga 'Olá, {self.nome_bot.capitalize()}'.")

    def parar(self):
        self._rodando = False

    def falar(self, mensagem: str, priorizar: bool = False):
        if not mensagem:
            return
        if self.on_falar is not None:
            try:
                self.on_falar(mensagem, priorizar)
            except Exception as e:
                print(f"[AVISO ON_FALAR]: {e}")
        if priorizar:
            with self._fala_queue.mutex:
                self._fala_queue.queue.clear()
        self._fala_queue.put(mensagem)

    def _configurar_engine_tts(self):
        engine = pyttsx3.init()
        engine.setProperty("rate", 175)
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

    def _loop_tts(self):
        engine = self._configurar_engine_tts()
        while self._rodando:
            try:
                texto = self._fala_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            with self._lock:
                self._falando = True

            try:
                engine.say(texto)
                engine.runAndWait()
            except Exception as e:
                print(f"[AVISO TTS]: {e}")
            finally:
                time.sleep(0.25)
                with self._lock:
                    self._falando = False
                self._fala_queue.task_done()

    def processar_chunk_audio(self, pcm_bytes: bytes) -> str | None:
        """Recebe bytes PCM 16-bit mono (16 kHz) enviados pelo navegador e alimenta o Vosk."""
        if not pcm_bytes or self._recognizer is None or self._model is None:
            return None

        with self._lock:
            if self._falando:
                return None

        # PCM 16-bit exige quantidade par de bytes (2 bytes por amostra)
        tamanho_valido = len(pcm_bytes) - (len(pcm_bytes) % 2)
        if tamanho_valido <= 0:
            return None

        audio_limpo = bytes(pcm_bytes[:tamanho_valido])

        # Evita mandar buffers totalmente zerados/silenciosos demais
        amostras = np.frombuffer(audio_limpo, dtype=np.int16)
        if amostras.size == 0 or int(np.max(np.abs(amostras))) < 120:
            return None

        try:
            with self._lock:
                if self._recognizer.AcceptWaveform(audio_limpo):
                    resultado = json.loads(self._recognizer.Result())
                    fala = resultado.get("text", "").strip()
                else:
                    fala = ""

            if fala:
                print(f"[OUVIDO]: {fala}")
                self._processar_fala(fala)
                return fala
        except Exception as e:
            print(f"[ERRO VOSK - RECRIANDO RECOGNIZER]: {e}")
            with self._lock:
                try:
                    self._recognizer = KaldiRecognizer(self._model, self.samplerate)
                except Exception as rec_err:
                    print(f"[FALHA AO RECRIAR RECOGNIZER]: {rec_err}")

        return None
    
    def _extrair_nome(self, texto_norm: str) -> str:
        padroes = [
            r"\bmeu nome e\s+([a-z]+(?:\s+[a-z]+)?)",
            r"\beu sou\s+([a-z]+(?:\s+[a-z]+)?)",
            r"\bme chamo\s+([a-z]+(?:\s+[a-z]+)?)",
            r"\bchamo\s+([a-z]+(?:\s+[a-z]+)?)",
        ]
        for padrao in padroes:
            m = re.search(padrao, texto_norm)
            if m:
                return m.group(1).strip().title()

        palavras = [p for p in texto_norm.split() if p not in {"ola", "oi", "o", "a", "e", "de", "da", "do"}]
        if not palavras:
            return "visitante"
        return " ".join(palavras[:2]).title()

    def _processar_fala(self, fala: str):
        texto = _normalizar(fala)

        with self._lock:
            estado_atual = self.estado

        if estado_atual == "AGUARDANDO_WAKE":
            tem_ola = "ola" in texto or "oi" in texto
            tem_nome_bot = self.nome_bot in texto
            if tem_nome_bot or (tem_ola and len(texto.split()) <= 3):
                with self._lock:
                    self.estado = "AGUARDANDO_NOME"
                self.falar("Olá, qual o seu nome?", priorizar=True)

        elif estado_atual == "AGUARDANDO_NOME":
            nome = self._extrair_nome(texto)
            with self._lock:
                self.nome_usuario = nome
                self.estado = "MONITORANDO"
                self._ultimo_aviso_limite = False

            self.falar(
                f"Olá, {nome}! Vamos iniciar o ciclo de {self.limite_agachamentos} agachamentos. "
                f"Mantenha o tronco ereto e dobre os joelhos ao agachar.",
                priorizar=True,
            )

        elif estado_atual == "MONITORANDO":
            if "reiniciar" in texto or "resetar" in texto:
                self.falar(f"Certo, {self.nome_usuario or 'você'}. Reinicie o ciclo quando estiver pronto.")

    def simular_ativacao_e_nome(self, nome: str = "Luana"):
        """Atalho para testes/apresentação caso o microfone não capte o áudio na sala."""
        nome_limpo = (nome or "Luana").strip().title()
        with self._lock:
            self.nome_usuario = nome_limpo
            self.estado = "MONITORANDO"
            self._ultimo_aviso_limite = False

        self.falar(
            f"Olá, {nome_limpo}! Instruções ativas: faça até {self.limite_agachamentos} agachamentos "
            f"dobrando os joelhos e mantendo a coluna ereta.",
            priorizar=True,
        )

    def notificar_repeticao(self, contador: int):
        with self._lock:
            if self.estado != "MONITORANDO":
                return
            nome = self.nome_usuario or "você"

        if contador < self.limite_agachamentos:
            self.falar(f"Boa, {nome}. {contador} de {self.limite_agachamentos}.")

    def notificar_postura_incorreta(self, cooldown: float = 4.5):
        agora = time.time()
        with self._lock:
            if self.estado != "MONITORANDO":
                return
            if agora - self._ultimo_aviso_postura < cooldown:
                return
            self._ultimo_aviso_postura = agora
            nome = self.nome_usuario or "você"

        self.falar(f"{nome}, atenção: coluna curvada! Dobre os joelhos e mantenha o tronco mais ereto.")

    def notificar_limite_atingido(self):
        with self._lock:
            if self.estado != "MONITORANDO" or self._ultimo_aviso_limite:
                return
            self._ultimo_aviso_limite = True
            nome = self.nome_usuario or "você"

        self.falar(
            f"{nome}, você concluiu os {self.limite_agachamentos} agachamentos do ciclo. "
            f"Reinicie o ciclo quando quiser continuar.",
            priorizar=True,
        )

    def notificar_reinicio_ciclo(self):
        with self._lock:
            self._ultimo_aviso_limite = False
            ativo = self.estado == "MONITORANDO"
            nome = self.nome_usuario or "você"

        if ativo:
            self.falar(f"Ciclo reiniciado, {nome}. Vamos para o próximo.")

    def status_dict(self):
        with self._lock:
            return {
                "estado": self.estado,
                "nome_usuario": self.nome_usuario,
                "nome_bot": self.nome_bot.capitalize(),
            }