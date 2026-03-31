/**
 * SupeRAG - Facial Authentication Module (CORRIGIDO)
 * Usa MediaPipe FaceLandmarker para detectar poses faciais
 */

import { FaceLandmarker, FilesetResolver } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3';

// ===== CONFIGURAÇÕES =====
const MAX_BIOMETRIC_ATTEMPTS = 3;
const MATCH_HOLD_MS = 800;
const ATTEMPT_EXPIRY_MS = 30 * 60 * 1000;

const STORAGE_KEYS = {
    attempts: 'superag_biometric_attempts',
    user: 'superag_biometric_user',
    expiry: 'superag_biometric_expiry'
};

const POSE_NAMES = {
    center: 'frente',
    left: 'esquerda',
    right: 'direita',
    up: 'cima',
    down: 'baixo'
};

// Sequência padrão de poses (fallback)
const DEFAULT_SEQUENCE = ['center', 'left', 'right', 'up', 'down'];

// ===== STATE =====
const state = {
    isFirstRun: false,
    isSubmitting: false,
    faceLandmarker: null,
    stream: null,
    animationId: null,
    preauthToken: null,
    challengeId: null,
    sequence: [...DEFAULT_SEQUENCE], // Inicializa com sequência padrão
    stepIndex: 0,
    samples: [],
    baseline: null,
    holdStart: null,
    failedAttempts: 0,
    currentUser: null,
    biometricMode: null,
    allowSkip: true, // Permite pular por padrão
    isDetecting: false // Flag para controlar o loop
};

// ===== DOM ELEMENTS =====
const $ = (id) => document.getElementById(id);
const form = $('login-form');
const loginBtn = $('login-btn');
const btnText = $('login-btn-text');
const spinner = $('login-spinner');
const alertBox = $('login-alert');
const card = $('login-card');
const firstRunNotice = $('first-run-notice');
const loginHint = $('login-hint');
const userInput = $('login-user');
const passInput = $('login-pass');
const togglePass = $('toggle-pass');
const eyeOff = $('eye-off');
const eyeOn = $('eye-on');
const bootstrapTokenWrap = $('bootstrap-token-wrap');
const bootstrapTokenInput = $('bootstrap-token');
const biometricPanel = $('biometric-panel');
const biometricWarning = $('biometric-warning');
const attemptBadge = $('attempt-badge');
const attemptCountText = $('attempt-count-text');
const biometricStatus = $('biometric-status');
const video = $('camera-video');
const faceCanvas = $('face-canvas');
const faceGuide = $('face-guide');
const currentPoseEl = $('current-pose');
const posePills = $('pose-pills');
const progressFill = $('progress-fill');
const btnStartCamera = $('btn-start-camera');
const btnRetry = $('btn-retry');
const btnSkip = $('btn-skip');
const btnCancel = $('btn-cancel');

// ===== UI HELPERS =====
function setLoading(loading, text = null) {
    state.isSubmitting = loading;
    if (loginBtn) loginBtn.disabled = loading;
    if (spinner) spinner.classList.toggle('hidden', !loading);
    if (btnText) {
        if (text) btnText.textContent = text;
        else if (loading) btnText.textContent = state.isFirstRun ? 'Criando...' : 'Verificando...';
        else btnText.textContent = state.isFirstRun ? 'Criar e Entrar' : 'Continuar';
    }
}

function showAlert(msg, type = 'error') {
    if (!alertBox) return;
    alertBox.className = 'rounded-xl px-4 py-3 text-sm border';
    if (type === 'error') {
        alertBox.classList.add('border-red-500/20', 'bg-red-500/5', 'text-red-400');
        card?.classList.add('shake');
        setTimeout(() => card?.classList.remove('shake'), 500);
    } else {
        alertBox.classList.add('border-emerald-500/20', 'bg-emerald-500/5', 'text-emerald-400');
    }
    alertBox.textContent = msg;
    alertBox.classList.remove('hidden');
}

function clearAlert() {
    alertBox?.classList.add('hidden');
}

function enableFirstRunMode() {
    state.isFirstRun = true;
    firstRunNotice?.classList.remove('hidden');
    bootstrapTokenWrap?.classList.remove('hidden');
    if (loginHint) loginHint.textContent = 'Crie o primeiro administrador.';
    if (btnText) btnText.textContent = 'Criar e Entrar';
    passInput?.setAttribute('autocomplete', 'new-password');
}

// ===== ATTEMPT PERSISTENCE =====
function loadAttempts(username) {
    try {
        const storedUser = localStorage.getItem(STORAGE_KEYS.user);
        const storedExpiry = localStorage.getItem(STORAGE_KEYS.expiry);
        const storedAttempts = localStorage.getItem(STORAGE_KEYS.attempts);
        if (storedUser !== username) { clearAttempts(); return 0; }
        if (storedExpiry && Date.now() > parseInt(storedExpiry, 10)) { clearAttempts(); return 0; }
        return parseInt(storedAttempts, 10) || 0;
    } catch (e) { return 0; }
}

function saveAttempts(username, attempts) {
    try {
        localStorage.setItem(STORAGE_KEYS.user, username);
        localStorage.setItem(STORAGE_KEYS.attempts, String(attempts));
        localStorage.setItem(STORAGE_KEYS.expiry, String(Date.now() + ATTEMPT_EXPIRY_MS));
    } catch (e) {}
}

function clearAttempts() {
    try {
        localStorage.removeItem(STORAGE_KEYS.user);
        localStorage.removeItem(STORAGE_KEYS.attempts);
        localStorage.removeItem(STORAGE_KEYS.expiry);
    } catch (e) {}
}

function updateAttemptsUI() {
    const attempts = state.failedAttempts;
    if (attempts > 0) {
        biometricWarning?.classList.remove('hidden');
        if (attemptCountText) attemptCountText.textContent = `Você usou ${attempts} de ${MAX_BIOMETRIC_ATTEMPTS} tentativas.`;
        if (attemptBadge) { attemptBadge.classList.remove('hidden'); attemptBadge.textContent = String(attempts); }
    } else {
        biometricWarning?.classList.add('hidden');
        attemptBadge?.classList.add('hidden');
    }
    if (attempts >= MAX_BIOMETRIC_ATTEMPTS || state.allowSkip) { 
        btnSkip?.classList.remove('hidden'); 
    }
}

function incrementFailedAttempts() {
    state.failedAttempts++;
    saveAttempts(state.currentUser, state.failedAttempts);
    updateAttemptsUI();
    if (state.failedAttempts >= MAX_BIOMETRIC_ATTEMPTS) {
        btnSkip?.classList.remove('hidden');
        showAlert('Limite de tentativas atingido. Você pode entrar sem biometria.', 'error');
    }
}

// ===== MEDIAPIPE =====
async function initFaceLandmarker() {
    try {
        if (biometricStatus) biometricStatus.textContent = 'Carregando modelo de detecção facial...';
        console.log('[FacialAuth] Carregando MediaPipe...');
        
        const filesetResolver = await FilesetResolver.forVisionTasks(
            'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm'
        );
        
        state.faceLandmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
            baseOptions: {
                modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
                delegate: 'GPU'
            },
            outputFaceBlendshapes: false,
            runningMode: 'VIDEO',
            numFaces: 1
        });
        
        console.log('[FacialAuth] MediaPipe carregado com sucesso!');
        if (biometricStatus) biometricStatus.textContent = 'Modelo carregado! Clique em Iniciar Câmera.';
        return true;
    } catch (err) {
        console.error('[FacialAuth] Erro ao carregar FaceLandmarker:', err);
        if (biometricStatus) biometricStatus.textContent = 'Erro ao carregar modelo.';
        return false;
    }
}

// ===== CAMERA =====
async function startCamera() {
    try {
        if (biometricStatus) biometricStatus.textContent = 'Acessando câmera...';
        console.log('[FacialAuth] Iniciando câmera...');
        
        state.stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } }
        });
        
        video.srcObject = state.stream;
        await video.play();
        
        faceCanvas.width = video.videoWidth;
        faceCanvas.height = video.videoHeight;
        
        btnStartCamera?.classList.add('hidden');
        
        // Garantir que temos uma sequência válida
        if (!state.sequence || state.sequence.length === 0) {
            console.log('[FacialAuth] Usando sequência padrão');
            state.sequence = [...DEFAULT_SEQUENCE];
        }
        
        state.stepIndex = 0;
        state.isDetecting = true;
        
        updatePoseUI(state.sequence[0]);
        
        if (biometricStatus) biometricStatus.textContent = 'Olhe para FRENTE e mantenha a posição.';
        
        console.log('[FacialAuth] Câmera iniciada. Sequência:', state.sequence);
        
        runDetectionLoop();
        return true;
    } catch (err) {
        console.error('[FacialAuth] Erro câmera:', err);
        if (biometricStatus) biometricStatus.textContent = 'Não foi possível acessar a câmera.';
        showAlert('Permita o acesso à câmera.', 'error');
        return false;
    }
}

function stopCamera() {
    state.isDetecting = false;
    if (state.animationId) { 
        cancelAnimationFrame(state.animationId); 
        state.animationId = null; 
    }
    if (state.stream) { 
        state.stream.getTracks().forEach(t => t.stop()); 
        state.stream = null; 
    }
    if (video) video.srcObject = null;
}

// ===== FACE DETECTION =====
function extractMetrics(landmarks) {
    if (!landmarks || landmarks.length < 468) return null;
    
    const leftEye = landmarks[33];
    const rightEye = landmarks[263];
    const nose = landmarks[1];
    const chin = landmarks[152];
    const forehead = landmarks[10];
    const leftCheek = landmarks[234];
    const rightCheek = landmarks[454];
    
    const eyeDistance = Math.sqrt(
        Math.pow(rightEye.x - leftEye.x, 2) + 
        Math.pow(rightEye.y - leftEye.y, 2)
    );
    
    const eyeCenter = { 
        x: (leftEye.x + rightEye.x) / 2, 
        y: (leftEye.y + rightEye.y) / 2 
    };
    
    const leftDist = Math.abs(nose.x - leftCheek.x);
    const rightDist = Math.abs(nose.x - rightCheek.x);
    const yaw = (rightDist - leftDist) / (leftDist + rightDist + 0.001);
    
    const noseToEye = eyeCenter.y - nose.y;
    const noseToChin = chin.y - nose.y;
    const pitch = noseToEye / (noseToChin + 0.001);
    
    const roll = Math.atan2(rightEye.y - leftEye.y, rightEye.x - leftEye.x);
    
    return { 
        yaw, 
        pitch, 
        roll, 
        eyeDistance, 
        faceWidth: Math.abs(rightCheek.x - leftCheek.x), 
        faceHeight: Math.abs(chin.y - forehead.y), 
        noseTip: { x: nose.x, y: nose.y, z: nose.z } 
    };
}

function classifyPose(metrics, baseline) {
    if (!metrics) return 'unknown';
    
    const yawThreshold = 0.12;
    const pitchThreshold = 0.10;
    const basePitch = baseline?.pitch || metrics.pitch;
    
    // Verificar esquerda/direita primeiro (yaw)
    if (metrics.yaw > yawThreshold) return 'left';
    if (metrics.yaw < -yawThreshold) return 'right';
    
    // Verificar cima/baixo (pitch relativo ao baseline)
    const pitchDiff = metrics.pitch - basePitch;
    if (pitchDiff > pitchThreshold) return 'down';
    if (pitchDiff < -pitchThreshold) return 'up';
    
    // Se não é nenhum dos extremos, é centro
    if (Math.abs(metrics.yaw) < yawThreshold && Math.abs(pitchDiff) < pitchThreshold) {
        return 'center';
    }
    
    return 'center';
}

function drawFaceOutline(landmarks) {
    if (!landmarks || !faceCanvas) return;
    
    const ctx = faceCanvas.getContext('2d');
    ctx.clearRect(0, 0, faceCanvas.width, faceCanvas.height);
    
    // Face oval
    const faceOval = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
    
    ctx.beginPath(); 
    ctx.strokeStyle = '#29a7ff'; 
    ctx.lineWidth = 2;
    
    faceOval.forEach((idx, i) => {
        const p = landmarks[idx];
        const x = p.x * faceCanvas.width;
        const y = p.y * faceCanvas.height;
        if (i === 0) ctx.moveTo(x, y); 
        else ctx.lineTo(x, y);
    });
    
    ctx.closePath(); 
    ctx.stroke();
    
    // Pontos dos olhos e nariz
    ctx.fillStyle = '#10b981';
    [landmarks[33], landmarks[263], landmarks[1]].forEach(p => {
        ctx.beginPath(); 
        ctx.arc(p.x * faceCanvas.width, p.y * faceCanvas.height, 4, 0, Math.PI * 2); 
        ctx.fill();
    });
}

function runDetectionLoop() {
    if (!state.isDetecting) return;
    
    if (!state.faceLandmarker || !video || !video.videoWidth) { 
        state.animationId = requestAnimationFrame(runDetectionLoop); 
        return; 
    }
    
    try {
        const results = state.faceLandmarker.detectForVideo(video, performance.now());
        
        if (results.faceLandmarks && results.faceLandmarks.length > 0) {
            const landmarks = results.faceLandmarks[0];
            
            faceGuide?.classList.add('detected');
            drawFaceOutline(landmarks);
            
            const metrics = extractMetrics(landmarks);
            const currentPose = classifyPose(metrics, state.baseline);
            const expectedPose = state.sequence[state.stepIndex];
            
            // Debug (pode remover depois)
            // console.log(`[Pose] Atual: ${currentPose}, Esperada: ${expectedPose}, Yaw: ${metrics?.yaw?.toFixed(2)}, Pitch: ${metrics?.pitch?.toFixed(2)}`);
            
            if (currentPose === expectedPose) {
                if (!state.holdStart) {
                    state.holdStart = Date.now();
                    console.log(`[FacialAuth] Pose ${expectedPose} detectada, iniciando contagem...`);
                }
                
                const elapsed = Date.now() - state.holdStart;
                const progress = Math.min(100, (elapsed / MATCH_HOLD_MS) * 100);
                
                if (progressFill) {
                    progressFill.style.width = `${progress}%`;
                }
                
                if (elapsed >= MATCH_HOLD_MS) {
                    console.log(`[FacialAuth] Pose ${expectedPose} capturada!`);
                    captureCurrentSample(landmarks, metrics, expectedPose);
                }
            } else {
                state.holdStart = null;
                if (progressFill) progressFill.style.width = '0%';
            }
        } else {
            faceGuide?.classList.remove('detected');
            faceCanvas?.getContext('2d')?.clearRect(0, 0, faceCanvas.width, faceCanvas.height);
            state.holdStart = null;
            if (progressFill) progressFill.style.width = '0%';
        }
    } catch (err) {
        console.error('[FacialAuth] Erro na detecção:', err);
    }
    
    state.animationId = requestAnimationFrame(runDetectionLoop);
}

function captureCurrentSample(landmarks, metrics, pose) {
    state.samples.push({ 
        pose, 
        timestamp: Date.now(), 
        landmarks: landmarks.map(l => ({ x: l.x, y: l.y, z: l.z })), 
        metrics 
    });
    
    // Marcar pill como concluída
    const pill = posePills?.querySelector(`[data-pose="${pose}"]`);
    pill?.classList.remove('active'); 
    pill?.classList.add('done');
    
    // Avançar para próxima pose
    state.stepIndex++; 
    state.holdStart = null;
    if (progressFill) progressFill.style.width = '0%';
    
    // Salvar baseline na primeira pose (center)
    if (pose === 'center' && !state.baseline) {
        state.baseline = metrics;
        console.log('[FacialAuth] Baseline salvo:', metrics);
    }
    
    // Verificar se completou todas as poses
    if (state.stepIndex >= state.sequence.length) {
        console.log('[FacialAuth] Todas as poses capturadas!');
        submitBiometric();
    } else {
        const nextPose = state.sequence[state.stepIndex];
        console.log(`[FacialAuth] Próxima pose: ${nextPose}`);
        updatePoseUI(nextPose);
    }
}

function updatePoseUI(pose) {
    if (currentPoseEl) currentPoseEl.textContent = POSE_NAMES[pose] || pose;
    
    posePills?.querySelectorAll('.pose-pill').forEach(pill => {
        pill.classList.remove('active');
        if (pill.dataset.pose === pose) pill.classList.add('active');
    });
    
    if (biometricStatus) biometricStatus.textContent = `Olhe para ${(POSE_NAMES[pose] || pose).toUpperCase()} e mantenha.`;
}

// ===== API =====
async function safeJson(r) { 
    try { return await r.json(); } 
    catch { return {}; } 
}

async function checkAuthState() {
    try {
        const res = await fetch('/auth/check', { 
            method: 'GET', 
            headers: { 'Accept': 'application/json' }, 
            credentials: 'same-origin' 
        });
        const data = await safeJson(res);
        
        if (data.authenticated) { 
            window.location.href = '/'; 
            return; 
        }
        
        if (data.bootstrap_required || data.has_users === false) {
            enableFirstRunMode();
        }
    } catch (e) { 
        console.warn('[FacialAuth] Erro auth check:', e); 
    }
}

async function handleLoginSubmit(e) {
    e.preventDefault();
    if (state.isSubmitting) return;
    
    clearAlert();
    
    const login = userInput?.value.trim() || '';
    const password = passInput?.value || '';
    const bootstrapToken = bootstrapTokenInput?.value.trim() || '';
    
    if (!login || !password) { 
        showAlert('Preencha login e senha.'); 
        return; 
    }
    
    state.currentUser = login;
    state.failedAttempts = loadAttempts(login);
    updateAttemptsUI();
    
    try {
        setLoading(true);
        
        // Bootstrap (primeiro usuário)
        if (state.isFirstRun) {
            const res = await fetch('/auth/bootstrap', { 
                method: 'POST', 
                headers: { 'Content-Type': 'application/json', 'Accept': 'application/json' }, 
                credentials: 'same-origin', 
                body: JSON.stringify({ login, password, profile_description: 'Administrador', bootstrap_token: bootstrapToken }) 
            });
            
            const data = await safeJson(res);
            if (!res.ok) throw new Error(data.detail || 'Falha no bootstrap');
            
            // Login após bootstrap
            const loginRes = await fetch('/auth/login', { 
                method: 'POST', 
                headers: { 'Content-Type': 'application/json', 'Accept': 'application/json' }, 
                credentials: 'same-origin', 
                body: JSON.stringify({ login, password }) 
            });
            
            if (loginRes.ok) { 
                clearAttempts(); 
                showAlert('Administrador criado!', 'success'); 
                setTimeout(() => window.location.href = '/', 500); 
                return; 
            }
        }
        
        // Tentar login-init (com biometria)
        const initRes = await fetch('/auth/login-init', { 
            method: 'POST', 
            headers: { 'Content-Type': 'application/json', 'Accept': 'application/json' }, 
            credentials: 'same-origin', 
            body: JSON.stringify({ login, password }) 
        });
        
        // Se endpoint não existe (404), fazer login simples
        if (initRes.status === 404) {
            console.log('[FacialAuth] Endpoint login-init não existe, usando login simples');
            const loginRes = await fetch('/auth/login', { 
                method: 'POST', 
                headers: { 'Content-Type': 'application/json', 'Accept': 'application/json' }, 
                credentials: 'same-origin', 
                body: JSON.stringify({ login, password }) 
            });
            
            const loginData = await safeJson(loginRes);
            if (!loginRes.ok) throw new Error(loginData.detail || 'Login ou senha inválidos');
            
            clearAttempts(); 
            showAlert('Acesso autorizado!', 'success'); 
            setTimeout(() => window.location.href = '/', 500); 
            return;
        }
        
        const initData = await safeJson(initRes);
        if (!initRes.ok) throw new Error(initData.detail || 'Falha na autenticação');
        
        console.log('[FacialAuth] login-init resposta:', initData);
        
        state.preauthToken = initData.preauth_token;
        const bio = initData.biometric || {};
        
        state.allowSkip = bio.allow_password_fallback !== false;
        
        if (bio.enrolled) { 
            state.biometricMode = 'verify'; 
            await startBiometricFlow(); 
        } else if (bio.can_enroll) { 
            state.biometricMode = 'enroll'; 
            await startBiometricFlow(); 
        } else { 
            await finalizeLogin(); 
        }
        
    } catch (err) { 
        showAlert(err.message || 'Falha na autenticação.'); 
    } finally { 
        setLoading(false); 
    }
}

async function startBiometricFlow() {
    console.log('[FacialAuth] Iniciando fluxo biométrico, modo:', state.biometricMode);
    
    // Esconder form, mostrar painel biométrico
    form?.classList.add('hidden');
    biometricPanel?.classList.remove('hidden');
    updateAttemptsUI();
    
    // Inicializar MediaPipe se necessário
    if (!state.faceLandmarker) { 
        const ok = await initFaceLandmarker(); 
        if (!ok) { 
            btnSkip?.classList.remove('hidden'); 
            return; 
        } 
    }
    
    // Sempre usar sequência padrão (não depende do backend)
    state.sequence = [...DEFAULT_SEQUENCE];
    state.stepIndex = 0;
    state.samples = [];
    state.baseline = null;
    state.challengeId = 'local-' + Date.now();
    
    console.log('[FacialAuth] Sequência de poses:', state.sequence);
    
    // Tentar obter challenge do backend (opcional)
    try {
        const challengeRes = await fetch('/auth/biometric/challenge', { 
            method: 'POST', 
            headers: { 'Content-Type': 'application/json', 'Accept': 'application/json' }, 
            credentials: 'same-origin', 
            body: JSON.stringify({ preauth_token: state.preauthToken, mode: state.biometricMode }) 
        });
        
        if (challengeRes.ok) {
            const challengeData = await safeJson(challengeRes);
            console.log('[FacialAuth] Challenge recebido:', challengeData);
            
            if (challengeData.challenge_id) {
                state.challengeId = challengeData.challenge_id;
            }
            if (challengeData.sequence && challengeData.sequence.length > 0) {
                state.sequence = challengeData.sequence;
            }
        } else {
            console.warn('[FacialAuth] Challenge endpoint falhou, usando sequência local');
        }
    } catch (err) { 
        console.warn('[FacialAuth] Erro ao obter challenge:', err);
    }
    
    // Atualizar UI
    posePills?.querySelectorAll('.pose-pill').forEach(p => p.classList.remove('active', 'done'));
    updatePoseUI(state.sequence[0]);
    
    if (biometricStatus) {
        biometricStatus.textContent = state.biometricMode === 'enroll' 
            ? 'Vamos cadastrar seu rosto. Clique em Iniciar Câmera.' 
            : 'Vamos verificar sua identidade. Clique em Iniciar Câmera.';
    }
    
    // Mostrar botão de pular sempre
    btnSkip?.classList.remove('hidden');
}

async function submitBiometric() {
    stopCamera();
    if (biometricStatus) biometricStatus.textContent = 'Processando biometria...';
    
    console.log('[FacialAuth] Enviando biometria, samples:', state.samples.length);
    
    try {
        const endpoint = state.biometricMode === 'enroll' 
            ? '/auth/biometric/enroll' 
            : '/auth/biometric/verify';
        
        const res = await fetch(endpoint, { 
            method: 'POST', 
            headers: { 'Content-Type': 'application/json', 'Accept': 'application/json' }, 
            credentials: 'same-origin', 
            body: JSON.stringify({ 
                preauth_token: state.preauthToken, 
                challenge_id: state.challengeId, 
                samples: state.samples 
            }) 
        });
        
        const data = await safeJson(res);
        
        if (res.ok) { 
            clearAttempts(); 
            showAlert(state.biometricMode === 'enroll' ? 'Biometria cadastrada!' : 'Identidade verificada!', 'success'); 
            setTimeout(() => window.location.href = '/', 800); 
        } else {
            throw new Error(data.detail || 'Falha na verificação biométrica');
        }
        
    } catch (err) { 
        console.error('[FacialAuth] Erro ao enviar biometria:', err);
        incrementFailedAttempts(); 
        if (biometricStatus) biometricStatus.textContent = 'Verificação falhou.'; 
        showAlert(err.message); 
        btnRetry?.classList.remove('hidden'); 
        btnStartCamera?.classList.add('hidden'); 
    }
}

async function finalizeLogin() {
    console.log('[FacialAuth] Finalizando login sem biometria');
    
    try {
        const res = await fetch('/auth/login-finalize', { 
            method: 'POST', 
            headers: { 'Content-Type': 'application/json', 'Accept': 'application/json' }, 
            credentials: 'same-origin', 
            body: JSON.stringify({ preauth_token: state.preauthToken }) 
        });
        
        const data = await safeJson(res);
        
        if (res.ok) { 
            clearAttempts(); 
            showAlert('Acesso autorizado!', 'success'); 
            setTimeout(() => window.location.href = '/', 500); 
        } else {
            throw new Error(data.detail || 'Falha ao finalizar login');
        }
    } catch (err) { 
        showAlert(err.message); 
    }
}

function resetBiometricState() {
    state.stepIndex = 0; 
    state.samples = []; 
    state.baseline = null; 
    state.holdStart = null;
    state.isDetecting = false;
    
    posePills?.querySelectorAll('.pose-pill').forEach(p => p.classList.remove('active', 'done'));
    
    if (progressFill) progressFill.style.width = '0%';
    
    if (state.sequence.length > 0) {
        updatePoseUI(state.sequence[0]);
    }
}

// ===== EVENT LISTENERS =====
togglePass?.addEventListener('click', () => {
    const isPassword = passInput?.type === 'password';
    if (passInput) passInput.type = isPassword ? 'text' : 'password';
    eyeOff?.classList.toggle('hidden', isPassword);
    eyeOn?.classList.toggle('hidden', !isPassword);
});

form?.addEventListener('submit', handleLoginSubmit);

btnStartCamera?.addEventListener('click', async () => {
    if (btnStartCamera) { 
        btnStartCamera.disabled = true; 
        btnStartCamera.textContent = 'Iniciando...'; 
    }
    await startCamera();
});

btnRetry?.addEventListener('click', async () => {
    btnRetry?.classList.add('hidden');
    if (btnStartCamera) { 
        btnStartCamera.classList.remove('hidden'); 
        btnStartCamera.disabled = false; 
        btnStartCamera.textContent = 'Iniciar Câmera'; 
    }
    clearAlert();
    resetBiometricState();
    await startBiometricFlow();
});

btnSkip?.addEventListener('click', async () => { 
    stopCamera(); 
    await finalizeLogin(); 
});

btnCancel?.addEventListener('click', () => {
    stopCamera();
    biometricPanel?.classList.add('hidden');
    form?.classList.remove('hidden');
    resetBiometricState();
    clearAlert();
});

// ===== INIT =====
console.log('[FacialAuth] Módulo carregado');
checkAuthState();
