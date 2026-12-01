import os
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, Response, jsonify, render_template_string, request, send_from_directory

from gerar_audios import gerar_audio_boas_vindas_com_nome

app = Flask(__name__)

PASTA_AUDIOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audios_base")
os.makedirs(PASTA_AUDIOS, exist_ok=True)

AUDIOS_INICIAIS = [
    "boas_vindas.mp3",
    "instrucoes.mp3",
    "postura_errada.wav",
    "ciclo_concluido.wav",
    "entendido.wav",
]

# Estados da Máquina de Estados
ESTADO_AGUARDANDO_INICIO = "AGUARDANDO_INICIO"
ESTADO_MENSAGEM_INICIAL = "MENSAGEM_INICIAL"
ESTADO_INFERENCIA_POSTURA = "INFERENCIA_POSTURA"
ESTADO_MENSAGEM_SUCESSO = "MENSAGEM_SUCESSO_TREINAMENTO"

# Configuração do MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)
mp_drawing = mp.solutions.drawing_utils

LEFT_SHOULDER = mp_pose.PoseLandmark.LEFT_SHOULDER.value
LEFT_HIP = mp_pose.PoseLandmark.LEFT_HIP.value
LEFT_KNEE = mp_pose.PoseLandmark.LEFT_KNEE.value
LEFT_ANKLE = mp_pose.PoseLandmark.LEFT_ANKLE.value

# Variáveis Globais e Sincronização entre Threads
_lock_estado = threading.Lock()
_lock_frame = threading.Lock()

estado_atual = ESTADO_AGUARDANDO_INICIO
nome_usuario = None
contador_agachamentos = 0
LIMITE_AGACHAMENTOS = 5
em_agachamento = False
inicio_ciclo = time.time()

# Persistência contínua de postura errada antes de disparar áudio
TEMPO_MIN_POSTURA_ERRADA = 1
inicio_postura_errada = None

# Buffer compartilhado pela Thread da Câmera
camera_ativa = False
_thread_camera_rodando = False
_ultimo_jpeg_pronto = None

# Controle de Áudio e Trava de Contagem/Fala até o usuário dizer "certo"
audio_em_reproducao = False
aguardando_confirmacao_certo = False
evento_audio_id = 0
evento_audio_atual = None


def _mimetype_por_extensao(filename: str) -> str:
    ext = os.path.splitext(filename.lower())[1]
    return "audio/wav" if ext == ".wav" else "audio/mpeg"


def _url_audio_se_existir(nome_arquivo: str) -> str | None:
    caminho = os.path.join(PASTA_AUDIOS, nome_arquivo)
    return f"/audio/{nome_arquivo}" if os.path.isfile(caminho) else None


def pode_falar_agora() -> bool:
    """Só libera nova fala se nenhum áudio estiver tocando e não estiver aguardando 'certo'."""
    return (not audio_em_reproducao) and (not aguardando_confirmacao_certo)


def disparar_evento_audio(
    texto: str,
    audio_url: str | None = None,
    acao_esperada: str | None = None,
    retornar_inicio_ao_terminar: bool = False,
    forcar: bool = False,
):
    """Registra um evento de áudio respeitando o bloqueio de reprodução e de confirmação."""
    global audio_em_reproducao, aguardando_confirmacao_certo, evento_audio_id, evento_audio_atual

    if not forcar and not pode_falar_agora():
        return False

    audio_em_reproducao = True
    if acao_esperada == "certo":
        aguardando_confirmacao_certo = True

    evento_audio_id += 1
    evento_audio_atual = {
        "id": evento_audio_id,
        "texto": texto,
        "audio_url": audio_url,
        "acao_esperada": acao_esperada,  # "iniciar", "certo" ou None
        "retornar_inicio_ao_terminar": retornar_inicio_ao_terminar,
    }
    return True


def calcular_angulo(p1, p2, p3):
    a, b, c = np.array(p1), np.array(p2), np.array(p3)
    rad = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angulo = np.abs(rad * 180.0 / np.pi)
    return int(360.0 - angulo if angulo > 180.0 else angulo)


def _resetar_para_aguardando_inicio():
    global estado_atual, contador_agachamentos, em_agachamento
    global audio_em_reproducao, aguardando_confirmacao_certo, inicio_postura_errada
    estado_atual = ESTADO_AGUARDANDO_INICIO
    contador_agachamentos = 0
    em_agachamento = False
    audio_em_reproducao = False
    aguardando_confirmacao_certo = False
    inicio_postura_errada = None


def processar_frame_bgr(frame):
    global estado_atual, contador_agachamentos, em_agachamento, inicio_postura_errada

    h, w, _ = frame.shape

    with _lock_estado:
        est = estado_atual
        nome_atual = nome_usuario or "você"
        cont = contador_agachamentos
        tocando = audio_em_reproducao
        esperando_certo = aguardando_confirmacao_certo

    status_hud = "Aguardando envio do nome..."
    cor_hud = (200, 200, 200)

    if est == ESTADO_AGUARDANDO_INICIO:
        status_hud = "Aguardando inicio (envie seu nome)"
        cor_hud = (200, 200, 200)

    elif est == ESTADO_MENSAGEM_INICIAL:
        status_hud = "Mensagem inicial - Fale INICIAR"
        cor_hud = (255, 215, 0)

    elif est == ESTADO_MENSAGEM_SUCESSO:
        status_hud = "Sucesso no treinamento! Concluido!"
        cor_hud = (0, 220, 255)

    elif est == ESTADO_INFERENCIA_POSTURA:
        # Rastreamento do esqueleto continua ativo o tempo todo neste estado
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)

        status_hud = "Inferencia: posicione-se na camera..."
        cor_hud = (255, 200, 0)

        if not results.pose_landmarks:
            with _lock_estado:
                inicio_postura_errada = None
        else:
            landmarks = results.pose_landmarks.landmark

            ombro = (int(landmarks[LEFT_SHOULDER].x * w), int(landmarks[LEFT_SHOULDER].y * h))
            quadril = (int(landmarks[LEFT_HIP].x * w), int(landmarks[LEFT_HIP].y * h))
            joelho = (int(landmarks[LEFT_KNEE].x * w), int(landmarks[LEFT_KNEE].y * h))
            tornozelo = (int(landmarks[LEFT_ANKLE].x * w), int(landmarks[LEFT_ANKLE].y * h))

            ang_tronco = calcular_angulo(ombro, quadril, joelho)
            ang_joelho = calcular_angulo(quadril, joelho, tornozelo)

            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2),
            )

            with _lock_estado:
                if estado_atual == ESTADO_INFERENCIA_POSTURA:
                    # 1. Descida correta (joelho dobrado e tronco ereto)
                    if ang_joelho <= 140 and ang_tronco >= 135:
                        inicio_postura_errada = None
                        if not aguardando_confirmacao_certo:
                            em_agachamento = True
                        status_hud = "POSTURA CERTA: Agachando com as pernas"
                        cor_hud = (0, 255, 0)

                    # 2. Subida concluindo agachamento certo (só conta se não estiver aguardando "certo")
                    elif ang_joelho > 150 and em_agachamento and not aguardando_confirmacao_certo:
                        inicio_postura_errada = None
                        em_agachamento = False
                        contador_agachamentos += 1
                        cont = contador_agachamentos

                        if contador_agachamentos >= LIMITE_AGACHAMENTOS:
                            estado_atual = ESTADO_MENSAGEM_SUCESSO
                            status_hud = "SUCESSO NO TREINAMENTO!"
                            cor_hud = (0, 220, 255)
                            disparar_evento_audio(
                                texto=(
                                    f"Parabens {nome_atual}, treinamento concluido"
                                ),
                                audio_url=_url_audio_se_existir("ciclo_concluido.wav"),
                                acao_esperada=None,
                                retornar_inicio_ao_terminar=True,
                                forcar=True,
                            )
                        else:
                            status_hud = f"AGACHAMENTO CERTO ({contador_agachamentos}/{LIMITE_AGACHAMENTOS})"
                            cor_hud = (0, 255, 0)
                            if pode_falar_agora():
                                disparar_evento_audio(
                                    texto=(
                                        f"Agachamento certo, {nome_atual}! {contador_agachamentos} de {LIMITE_AGACHAMENTOS}. "
                                        f"Fale certo para continuar."
                                    ),
                                    audio_url=None,
                                    acao_esperada="certo",
                                )

                    # 3. Postura errada (exige >= 2.0s seguidos nessa condição antes de falar)
                    elif ang_tronco < 135 and ang_joelho > 140:
                        em_agachamento = False
                        agora = time.time()
                        if inicio_postura_errada is None:
                            inicio_postura_errada = agora

                        duracao_erro = agora - inicio_postura_errada
                        status_hud = f"POSTURA ERRADA: Coluna curvada! ({duracao_erro:.1f}s)"
                        cor_hud = (0, 0, 255)

                        if duracao_erro >= TEMPO_MIN_POSTURA_ERRADA and pode_falar_agora():
                            inicio_postura_errada = None
                            disparar_evento_audio(
                                texto=(
                                    f"{nome_atual}, postura errada! Dobre apenas seus joelhos para abaixar. "
                                    f"Fale certo quando estiver pronto."
                                ),
                                audio_url=_url_audio_se_existir("postura_errada.wav"),
                                acao_esperada="certo",
                            )

                    else:
                        inicio_postura_errada = None
                        status_hud = "Postura Neutra / Em pe"
                        cor_hud = (255, 200, 0)

                tocando = audio_em_reproducao
                esperando_certo = aguardando_confirmacao_certo

    if tocando:
        sub_status = "Audio tocando (falas pausadas)"
    elif esperando_certo:
        sub_status = "Contagem travada - Fale CERTO para continuar"
    else:
        sub_status = f"Estado: {est}"

    tempo_decorrido = int(time.time() - inicio_ciclo)
    exibir_nome = nome_usuario or "Nao informado"

    cv2.rectangle(frame, (0, 0), (w, 105), (30, 30, 30), -1)
    cv2.putText(frame, status_hud, (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, cor_hud, 2)
    cv2.putText(
        frame,
        f"{sub_status} | Tempo: {tempo_decorrido}s",
        (20, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (200, 200, 200),
        1,
    )
    cv2.putText(
        frame,
        f"Agachamentos: {cont}/{LIMITE_AGACHAMENTOS}",
        (20, 74),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255),
        1,
    )
    cv2.putText(
        frame,
        f"Usuario: {exibir_nome}",
        (20, 96),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (180, 255, 180),
        1,
    )

    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    return buffer.tobytes() if ok else None


def _worker_camera_pc():
    global _thread_camera_rodando, _ultimo_jpeg_pronto, camera_ativa

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERRO] Não foi possível abrir a webcam do PC.")
        camera_ativa = False
        _thread_camera_rodando = False
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    try:
        while camera_ativa:
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.03)
                continue

            frame = cv2.flip(frame, 1)
            jpeg_bytes = processar_frame_bgr(frame)
            if jpeg_bytes is not None:
                with _lock_frame:
                    _ultimo_jpeg_pronto = jpeg_bytes

            time.sleep(0.02)
    finally:
        cap.release()
        _thread_camera_rodando = False


def iniciar_thread_camera():
    global camera_ativa, _thread_camera_rodando
    camera_ativa = True
    if not _thread_camera_rodando:
        _thread_camera_rodando = True
        t = threading.Thread(target=_worker_camera_pc, daemon=True)
        t.start()


def parar_thread_camera():
    global camera_ativa
    camera_ativa = False


def gerar_stream_mjpeg():
    while camera_ativa:
        with _lock_frame:
            frame_bytes = _ultimo_jpeg_pronto

        if frame_bytes is None:
            time.sleep(0.04)
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )
        time.sleep(0.033)


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="pt-br">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Monitor Ergonómico - UFSC Blumenau</title>
    <style>
        body { font-family: Arial, sans-serif; background-color: #121212; color: white; text-align: center; margin: 0; padding: 15px; }
        .container { max-width: 840px; margin: auto; }
        .form-box { background: #1e1e1e; padding: 15px; border-radius: 8px; margin-bottom: 12px; display: flex; gap: 10px; justify-content: center; flex-wrap: wrap; }
        #previewProcessed { border: 3px solid #333; border-radius: 8px; width: 100%; max-width: 720px; background-color: #1e1e1e; min-height: 360px; object-fit: contain; display: block; margin: auto; }
        .controles { margin-top: 14px; display: flex; gap: 10px; justify-content: center; flex-wrap: wrap; }
        input { padding: 12px; font-size: 15px; border-radius: 5px; border: 1px solid #444; background: #222; color: white; min-width: 220px; }
        button { background-color: #008CBA; color: white; border: none; padding: 12px 20px; font-size: 15px; border-radius: 5px; cursor: pointer; font-weight: bold; }
        button:hover { background-color: #005f73; }
        button.iniciar { background-color: #2e7d32; }
        button.iniciar:hover { background-color: #1b5e20; }
        button.acao { background-color: #ef6c00; font-size: 16px; }
        button.acao:hover { background-color: #e65100; }
        button.cam { background-color: #1565c0; }
        button.cam.ativo { background-color: #c62828; }
        button:disabled { opacity: 0.45; cursor: not-allowed; }
        .status-bar { margin-top: 10px; font-size: 14px; color: #bbb; }
        #fraseServidor { margin-top: 8px; font-size: 15px; color: #90caf9; min-height: 22px; font-weight: bold; }
        #textoOuvido { margin-top: 4px; font-size: 13px; color: #a5d6a7; min-height: 18px; }
    </style>
</head>
<body>
    <div class="container">
        <h2>Sistema Inteligente de Monitoramento Ergonómico</h2>

        <form class="form-box" onsubmit="enviarNome(event)">
            <input type="text" id="inputNome" placeholder="Digite seu nome..." required>
            <button type="submit" class="iniciar">Enviar Nome</button>
        </form>

        <img id="previewProcessed" alt="Clique em Ativar Câmera do PC...">

        <div class="controles">
            <button id="btnCam" class="cam" type="button" onclick="alternarCamera()">Ativar Câmera</button>
            <button id="btnComando" class="acao" type="button" onclick="enviarConfirmacao()" disabled>Aguardando...</button>
            <button type="button" onclick="reiniciarTudo()">Reiniciar Fluxo</button>
        </div>

        <div class="status-bar">
            <span id="statusEstado">Estado: AGUARDANDO_INICIO</span> |
            <span id="statusSessao">Usuário: -</span> |
            <span id="statusAudio">Áudio: livre</span> |
            <span id="statusMic">Mic: iniciando...</span>
        </div>
        <div id="fraseServidor">Digite seu nome e clique em "Enviar Nome" para começar.</div>
        <div id="textoOuvido"></div>
    </div>

    <script>
        let playerAtual = null;
        let audioTocando = false;
        let watchdogAudio = null;
        let camAtiva = false;
        let ultimoEventoId = 0;
        let acaoPendente = null;
        let retornarInicioAoTerminar = false;
        let enviandoConfirmacao = false;

        let reconhecimentoVoz = null;
        let micAtivo = false;

        function mostrarMensagemTela(msg) {
            const el = document.getElementById('fraseServidor');
            if (el) el.textContent = msg;
        }

        function atualizarBotaoAcao(acao) {
            acaoPendente = acao;
            const btn = document.getElementById('btnComando');
            if (!btn) return;
            if (acao === 'iniciar') {
                btn.disabled = false;
                btn.textContent = 'INICIAR Treinamento';
            } else if (acao === 'certo') {
                btn.disabled = false;
                btn.textContent = 'CERTO (Continuar)';
            } else {
                btn.disabled = true;
                btn.textContent = 'Aguardando...';
            }
        }

        function pararQualquerAudioAtual() {
            if (playerAtual) {
                try {
                    playerAtual.onended = null;
                    playerAtual.onerror = null;
                    playerAtual.pause();
                    playerAtual.currentTime = 0;
                } catch (e) {}
                playerAtual = null;
            }
            if ('speechSynthesis' in window) {
                try { window.speechSynthesis.cancel(); } catch (e) {}
            }
        }

        function pausarMicrofone() {
            if (reconhecimentoVoz && micAtivo) {
                try { reconhecimentoVoz.abort(); } catch (e) {}
                micAtivo = false;
            }
            const micEl = document.getElementById('statusMic');
            if (micEl) micEl.textContent = 'Mic: pausado (áudio tocando)';
        }

        function retomarMicrofone() {
            if (!reconhecimentoVoz) return;
            if (audioTocando || micAtivo) return;
            try {
                reconhecimentoVoz.start();
            } catch (e) {}
        }

        function notificarFimAudio() {
            audioTocando = false;
            const statusAudioEl = document.getElementById('statusAudio');
            if (statusAudioEl) statusAudioEl.textContent = 'Áudio: livre';

            if (watchdogAudio) {
                clearTimeout(watchdogAudio);
                watchdogAudio = null;
            }

            const voltarInicio = retornarInicioAoTerminar;
            retornarInicioAoTerminar = false;

            fetch('/audio_concluido', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ retornar_inicio: voltarInicio })
            }).catch(() => {});

            setTimeout(retomarMicrofone, 200);
        }

        function iniciarWatchdogAudio() {
            if (watchdogAudio) clearTimeout(watchdogAudio);
            watchdogAudio = setTimeout(() => {
                if (audioTocando) {
                    pararQualquerAudioAtual();
                    notificarFimAudio();
                }
            }, 9500);
        }

        function reproduzirEventoAudio(evento) {
            if (!evento) return;
            if (audioTocando) return;

            pararQualquerAudioAtual();
            pausarMicrofone();

            if (evento.texto) mostrarMensagemTela(evento.texto);
            atualizarBotaoAcao(evento.acao_esperada || null);
            retornarInicioAoTerminar = Boolean(evento.retornar_inicio_ao_terminar);

            audioTocando = true;
            const statusAudioEl = document.getElementById('statusAudio');
            if (statusAudioEl) statusAudioEl.textContent = 'Áudio: tocando...';
            iniciarWatchdogAudio();

            if (evento.audio_url) {
                try {
                    const som = new Audio(evento.audio_url);
                    playerAtual = som;
                    som.onended = () => notificarFimAudio();
                    som.onerror = () => falarComSpeechSynthesis(evento.texto);
                    som.play().catch(() => falarComSpeechSynthesis(evento.texto));
                    return;
                } catch (e) {}
            }

            falarComSpeechSynthesis(evento.texto);
        }

        function falarComSpeechSynthesis(texto) {
            if (!('speechSynthesis' in window) || !texto) {
                notificarFimAudio();
                return;
            }
            try {
                window.speechSynthesis.cancel();
                const utt = new SpeechSynthesisUtterance(texto);
                utt.lang = 'pt-BR';
                utt.rate = 1.05;
                const vozes = window.speechSynthesis.getVoices();
                const vozPt = vozes.find(v => v.lang && v.lang.toLowerCase().startsWith('pt'));
                if (vozPt) utt.voice = vozPt;

                utt.onend = () => notificarFimAudio();
                utt.onerror = () => notificarFimAudio();
                window.speechSynthesis.speak(utt);
            } catch (e) {
                notificarFimAudio();
            }
        }

        function normalizarTexto(txt) {
            return (txt || '')
                .toLowerCase()
                .normalize('NFD')
                .replace(/[\u0300-\u036f]/g, '')
                .trim();
        }

        function comandoReconhecidoNoTexto(textoNormalizado) {
            if (!textoNormalizado) return null;

            if (
                textoNormalizado.includes('iniciar') ||
                textoNormalizado.includes('inicia') ||
                textoNormalizado.includes('comecar')
            ) {
                return 'iniciar';
            }

            if (
                /\bcerto\b/.test(textoNormalizado) ||
                textoNormalizado.includes('certo') ||
                textoNormalizado.includes('certa') ||
                textoNormalizado.includes('pronto')
            ) {
                return 'certo';
            }

            return null;
        }

        function iniciarReconhecimentoVozNavegador() {
            const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
            const SpeechGrammar = window.SpeechGrammarList || window.webkitSpeechGrammarList;
            const micEl = document.getElementById('statusMic');

            if (!SpeechRec) {
                if (micEl) micEl.textContent = 'Mic: não suportado neste navegador';
                return;
            }

            try {
                const rec = new SpeechRec();
                rec.lang = 'pt-BR';
                rec.continuous = true;
                rec.interimResults = true;
                rec.maxAlternatives = 3;

                if (SpeechGrammar) {
                    const gramatica = '#JSGF V1.0; grammar comandos; public <comando> = iniciar | comecar | certo | pronto ;';
                    const listaGramatica = new SpeechGrammar();
                    listaGramatica.addFromString(gramatica, 1);
                    rec.grammars = listaGramatica;
                }

                rec.onstart = () => {
                    micAtivo = true;
                    if (micEl && !audioTocando) micEl.textContent = 'Mic: ouvindo...';
                };

                rec.onresult = (event) => {
                    if (audioTocando || !acaoPendente || enviandoConfirmacao) return;

                    for (let i = event.resultIndex; i < event.results.length; i++) {
                        const res = event.results[i];
                        for (let alt = 0; alt < res.length; alt++) {
                            const bruto = res[alt].transcript;
                            const norm = normalizarTexto(bruto);
                            const ouvidoEl = document.getElementById('textoOuvido');
                            if (ouvidoEl && bruto.trim()) {
                                ouvidoEl.textContent = 'Ouvido: "' + bruto.trim() + '"';
                            }

                            const cmd = comandoReconhecidoNoTexto(norm);
                            if (cmd && cmd === acaoPendente) {
                                enviarConfirmacao(cmd);
                                return;
                            }
                        }
                    }
                };

                rec.onerror = (e) => {
                    micAtivo = false;
                    if (micEl && !audioTocando) {
                        micEl.textContent = 'Mic: ' + (e.error || 'aguardando');
                    }
                };

                rec.onend = () => {
                    micAtivo = false;
                    if (!audioTocando) {
                        setTimeout(retomarMicrofone, 250);
                    }
                };

                reconhecimentoVoz = rec;
                rec.start();
            } catch (e) {
                if (micEl) micEl.textContent = 'Mic: erro ao iniciar';
            }
        }

        // Polling para sincronizar estado e novos eventos de áudio
        setInterval(async () => {
            try {
                const resp = await fetch('/estado?ultimo_id=' + ultimoEventoId);
                if (!resp.ok) return;
                const data = await resp.json();

                document.getElementById('statusEstado').textContent = 'Estado: ' + data.estado;
                document.getElementById('statusSessao').textContent = 'Usuário: ' + (data.nome || '-');

                if (data.estado === 'AGUARDANDO_INICIO' && !audioTocando) {
                    atualizarBotaoAcao(null);
                }

                if (data.evento && data.evento.id > ultimoEventoId && !audioTocando) {
                    ultimoEventoId = data.evento.id;
                    reproduzirEventoAudio(data.evento);
                }
            } catch (e) {}
        }, 300);

        async function enviarNome(event) {
            event.preventDefault();
            const nome = document.getElementById('inputNome').value.trim();
            if (!nome) return;

            pararQualquerAudioAtual();
            audioTocando = false;

            const resp = await fetch('/iniciar', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ nome })
            });
            const data = await resp.json();
            if (!resp.ok) {
                mostrarMensagemTela(data.erro || 'Erro ao enviar nome.');
                return;
            }
            if (data.evento && data.evento.id > ultimoEventoId) {
                ultimoEventoId = data.evento.id;
                reproduzirEventoAudio(data.evento);
            }
        }

        async function enviarConfirmacao(comandoForcado = null) {
            const comando = comandoForcado || acaoPendente;
            if (!comando || enviandoConfirmacao) return;

            enviandoConfirmacao = true;
            try {
                const resp = await fetch('/confirmar', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ comando })
                });
                const data = await resp.json();
                if (resp.ok) {
                    atualizarBotaoAcao(null);
                    if (data.evento && data.evento.id > ultimoEventoId) {
                        ultimoEventoId = data.evento.id;
                        reproduzirEventoAudio(data.evento);
                    } else {
                        mostrarMensagemTela(data.mensagem || 'Entendido.');
                    }
                }
            } finally {
                enviandoConfirmacao = false;
            }
        }

        async function alternarCamera() {
            const btn = document.getElementById('btnCam');
            const imgEl = document.getElementById('previewProcessed');
            const novoEstado = !camAtiva;

            const resp = await fetch('/camera', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ ativa: novoEstado })
            });
            const data = await resp.json();
            camAtiva = Boolean(data.ativa);

            if (camAtiva) {
                imgEl.src = '/video_feed?t=' + Date.now();
                btn.textContent = 'Desativar Câmera';
                btn.classList.add('ativo');
            } else {
                imgEl.removeAttribute('src');
                btn.textContent = 'Ativar Câmera';
                btn.classList.remove('ativo');
            }
        }

        function reiniciarTudo() {
            pararQualquerAudioAtual();
            audioTocando = false;
            fetch('/reset', { method: 'POST' })
                .then(r => r.json())
                .then(data => {
                    atualizarBotaoAcao(null);
                    mostrarMensagemTela(data.mensagem || 'Fluxo reiniciado.');
                    retomarMicrofone();
                });
        }

        iniciarReconhecimentoVozNavegador();
    </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/audio/<path:filename>")
def servir_audio(filename):
    return send_from_directory(PASTA_AUDIOS, filename, mimetype=_mimetype_por_extensao(filename))


@app.route("/camera", methods=["POST"])
def controlar_camera():
    dados = request.get_json(silent=True) or {}
    ativar = bool(dados.get("ativa", False))
    if ativar:
        iniciar_thread_camera()
    else:
        parar_thread_camera()
    return jsonify({"ativa": camera_ativa})


@app.route("/video_feed")
def video_feed():
    if not camera_ativa:
        return Response(status=204)
    return Response(
        gerar_stream_mjpeg(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/estado")
def obter_estado():
    ultimo_id = request.args.get("ultimo_id", default=0, type=int)
    with _lock_estado:
        ev = (
            evento_audio_atual
            if (evento_audio_atual is not None and evento_audio_atual["id"] > ultimo_id)
            else None
        )
        return jsonify({
            "estado": estado_atual,
            "nome": nome_usuario,
            "agachamentos": contador_agachamentos,
            "limite": LIMITE_AGACHAMENTOS,
            "audio_tocando": audio_em_reproducao,
            "aguardando_certo": aguardando_confirmacao_certo,
            "evento": ev,
        })


@app.route("/audio_concluido", methods=["POST"])
def audio_concluido():
    global audio_em_reproducao
    dados = request.get_json(silent=True) or {}
    retornar_inicio = bool(dados.get("retornar_inicio", False))

    with _lock_estado:
        audio_em_reproducao = False
        if retornar_inicio and estado_atual == ESTADO_MENSAGEM_SUCESSO:
            _resetar_para_aguardando_inicio()

    return jsonify({"ok": True})


@app.route("/iniciar", methods=["POST"])
def iniciar():
    global estado_atual, nome_usuario, contador_agachamentos, em_agachamento
    global inicio_ciclo, aguardando_confirmacao_certo, inicio_postura_errada

    dados = request.get_json(silent=True) or {}
    nome = (dados.get("nome") or "").strip()
    if not nome:
        return jsonify({"erro": "Nome obrigatório"}), 400

    nome_fmt = nome.title()

    def _gerar_bg(n: str):
        try:
            gerar_audio_boas_vindas_com_nome(n)
        except Exception as e:
            print(f"[AVISO GERAR BOAS-VINDAS]: {e}")

    threading.Thread(target=_gerar_bg, args=(nome_fmt,), daemon=True).start()

    frase_inicial = (
        f"Bem vindo ao ergo {nome_fmt}, aprenda a pegar carga de maneira ergonomica comigo. "
        f"Fale iniciar para comecar."
    )

    with _lock_estado:
        nome_usuario = nome_fmt
        estado_atual = ESTADO_MENSAGEM_INICIAL
        contador_agachamentos = 0
        em_agachamento = False
        aguardando_confirmacao_certo = False
        inicio_postura_errada = None
        inicio_ciclo = time.time()

        disparar_evento_audio(
            texto=frase_inicial,
            audio_url=None,
            acao_esperada="iniciar",
            forcar=True,
        )
        ev = evento_audio_atual

    return jsonify({"nome": nome_usuario, "estado": estado_atual, "evento": ev})


@app.route("/confirmar", methods=["POST"])
def confirmar_comando():
    global estado_atual, inicio_ciclo, aguardando_confirmacao_certo, inicio_postura_errada

    dados = request.get_json(silent=True) or {}
    comando = (dados.get("comando") or "").strip().lower()

    with _lock_estado:
        if audio_em_reproducao:
            return jsonify({"erro": "Aguarde o audio terminar."}), 409

        nome_atual = nome_usuario or "você"
        url_entendido = _url_audio_se_existir("entendido.wav")

        if comando == "iniciar" and estado_atual == ESTADO_MENSAGEM_INICIAL:
            estado_atual = ESTADO_INFERENCIA_POSTURA
            aguardando_confirmacao_certo = False
            inicio_postura_errada = None
            inicio_ciclo = time.time()
            disparar_evento_audio(
                texto=f"Entendido, {nome_atual}. Pode comecar os agachamentos.",
                audio_url=url_entendido,
                acao_esperada=None,
                forcar=True,
            )
            return jsonify({
                "estado": estado_atual,
                "mensagem": "Entendido! Inferencia da postura iniciada.",
                "evento": evento_audio_atual,
            })

        if comando == "certo" and estado_atual == ESTADO_INFERENCIA_POSTURA and aguardando_confirmacao_certo:
            aguardando_confirmacao_certo = False
            inicio_postura_errada = None
            disparar_evento_audio(
                texto="Entendido.",
                audio_url=url_entendido,
                acao_esperada=None,
                forcar=True,
            )
            return jsonify({
                "estado": estado_atual,
                "mensagem": "Entendido! Contagem e falas liberadas.",
                "evento": evento_audio_atual,
            })

        return jsonify({
            "erro": f"Comando '{comando}' invalido no estado atual ({estado_atual})."
        }), 400


@app.route("/reset", methods=["POST"])
def reset_ciclo():
    with _lock_estado:
        _resetar_para_aguardando_inicio()
    return jsonify({"mensagem": "Fluxo retornado para Aguardando Inicio."})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)