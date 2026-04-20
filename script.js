// ═══════════════════════════════════════════════════════════
//  EcoCycle AI — script.js (MINOR FIXED VERSION)
// ═══════════════════════════════════════════════════════════

// ✅ SAFE FETCH (no change)
function api(url, opts = {}) {
    const sep = url.includes('?') ? '&' : '?';
    return fetch(url + sep + '_=' + Date.now(), {
        cache: 'no-store',
        credentials: 'same-origin',
        ...opts
    });
}

// ✅ SAFE ELEMENT GETTER (NEW - prevents crash)
function el(id) {
    return document.getElementById(id);
}

// ── TOAST (same)
function toast(msg, duration = 3000) {
    let t = el('tst');
    if (!t) {
        t = document.createElement('div');
        t.id = 'tst';
        t.style.cssText = `
            position:fixed;bottom:20px;right:20px;
            background:#000;color:#fff;padding:10px 15px;
            border-radius:8px;z-index:9999;
        `;
        document.body.appendChild(t);
    }
    t.textContent = msg;
    t.style.display = 'block';
    setTimeout(() => t.style.display = 'none', duration);
}

// ── POINTS UI (FIXED SAFE)
function updatePtsUI(pts) {
    const ids = ['pts', 'h-pt'];
    ids.forEach(id => {
        const e = el(id);
        if (e) e.textContent = pts;
    });
}

// ── SESSION CHECK (FIXED)
async function checkSession() {
    try {
        const res = await api('/api/me');
        const data = await res.json();
        if (data.logged_in) updatePtsUI(data.points);
    } catch {}
}

// ── DROP ZONE (NO CHANGE LOGIC, SAFE WRAP)
const dropZone = el('dz');
const fileInput = el('fi');
const prevImg = el('pi');
const scanBeam = el('sb');
const analyzeBtn = el('anBtn');

let selectedFile = null;

if (dropZone && fileInput) {
    dropZone.onclick = () => fileInput.click();

    dropZone.ondragover = e => {
        e.preventDefault();
        dropZone.classList.add('ov');
    };

    dropZone.ondragleave = () => dropZone.classList.remove('ov');

    dropZone.ondrop = e => {
        e.preventDefault();
        dropZone.classList.remove('ov');
        selectedFile = e.dataTransfer.files[0];
        showPreview();
    };
}

if (fileInput) {
    fileInput.onchange = e => {
        selectedFile = e.target.files[0];
        showPreview();
    };
}

// ── PREVIEW (SAFE)
function showPreview() {
    if (!selectedFile) return;

    const reader = new FileReader();
    reader.onload = e => {
        if (prevImg) {
            prevImg.src = e.target.result;
            prevImg.style.display = 'block';
        }
        if (analyzeBtn) analyzeBtn.style.display = 'block';
    };
    reader.readAsDataURL(selectedFile);
}

// ── CLASSIFY (IMPORTANT FIXED)
if (analyzeBtn) {
    analyzeBtn.onclick = async () => {

        if (!selectedFile) {
            toast("Select image first");
            return;
        }

        analyzeBtn.disabled = true;

        if (scanBeam) scanBeam.classList.add('on');

        const formData = new FormData();
        formData.append('image', selectedFile);

        try {
            const res = await api('/api/classify', {
                method: 'POST',
                body: formData
            });

            if (res.status === 401 || res.redirected) {
                window.location.href = '/login';
                return;
            }

            const data = await res.json();

            // ✅ SAFE UPDATE
            if (el('wc')) el('wc').textContent = data.class || '-';
            if (el('wa')) el('wa').textContent = data.action || '-';
            if (el('cbadge')) el('cbadge').textContent = (data.conf || '-') + '%';

            if (data.points) updatePtsUI(data.points);

            toast("Analysis done +10 pts");

        } catch {
            toast("Error");
        }

        analyzeBtn.disabled = false;
        if (scanBeam) scanBeam.classList.remove('on');
    };
}

// ── LOAD POINTS (SAFE)
async function loadPoints() {
    try {
        const res = await api('/api/points');
        if (!res.ok) return;
        const data = await res.json();
        updatePtsUI(data.points);
    } catch {}
}

// ── INTERVALS
setInterval(loadPoints, 8000);

// ── INIT
checkSession();
loadPoints();