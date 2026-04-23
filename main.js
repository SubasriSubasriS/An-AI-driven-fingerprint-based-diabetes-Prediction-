// ── PARTICLES ──────────────────────────────────────────────
function createParticles() {
  const container = document.getElementById('particles');
  if (!container) return;
  for (let i = 0; i < 20; i++) {
    const p = document.createElement('div');
    p.className = 'particle';
    const size = Math.random() * 4 + 2;
    p.style.cssText = `
      width: ${size}px; height: ${size}px;
      left: ${Math.random() * 100}%;
      animation-duration: ${Math.random() * 15 + 10}s;
      animation-delay: ${Math.random() * 10}s;
    `;
    container.appendChild(p);
  }
}
createParticles();

// ── FLASH AUTO-DISMISS ─────────────────────────────────────
document.querySelectorAll('.flash').forEach(el => {
  setTimeout(() => { el.style.opacity = '0'; el.style.transform = 'translateX(30px)'; el.style.transition = 'all 0.4s'; setTimeout(() => el.remove(), 400); }, 4000);
});

// ── FILE UPLOAD PREVIEW ────────────────────────────────────
function setupFilePreview(inputId, previewId, imgId, nameId) {
  const input = document.getElementById(inputId);
  if (!input) return;
  input.addEventListener('change', function() {
    if (this.files && this.files[0]) {
      const file = this.files[0];
      const reader = new FileReader();
      reader.onload = function(e) {
        const preview = document.getElementById(previewId);
        const img = document.getElementById(imgId);
        const name = document.getElementById(nameId);
        if (preview && img && name) {
          img.src = e.target.result;
          name.textContent = file.name;
          preview.style.display = 'block';
          preview.previousElementSibling.style.display = 'none';
        }
      };
      reader.readAsDataURL(file);
    }
  });
}

setupFilePreview('fpInput', 'uploadPreview', 'previewImg', 'previewName');
setupFilePreview('sugarFpInput', 'sugarPreview', 'sugarPreviewImg', 'sugarPreviewName');

// ── PROCESSING ANIMATION ───────────────────────────────────
const predForm = document.getElementById('predForm');
if (predForm) {
  predForm.addEventListener('submit', function(e) {
    const file = document.getElementById('fpInput');
    if (!file || !file.files.length) return;
    const overlay = document.getElementById('processingOverlay');
    if (overlay) {
      overlay.style.display = 'flex';
      const steps = ['ps1','ps2','ps3','ps4'];
      const delays = [600, 1400, 2200, 3000];
      const percents = [25, 50, 75, 100];
      steps.forEach((id, i) => {
        setTimeout(() => {
          const el = document.getElementById(id);
          if (el) el.classList.add('active');
          const fill = document.getElementById('procFill');
          if (fill) fill.style.width = percents[i] + '%';
          if (i > 0) {
            const prev = document.getElementById(steps[i-1]);
            if (prev) { prev.classList.remove('active'); prev.classList.add('done'); }
          }
        }, delays[i]);
      });
    }
  });
}

// ── SUGAR CHART ────────────────────────────────────────────
if (window._sugarData && window._sugarLabels) {
  const canvas = document.getElementById('sugarChart');
  if (canvas) {
    const script = document.createElement('script');
    script.src = 'https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.0/chart.umd.min.js';
    script.onload = function() {
      const ctx = canvas.getContext('2d');
      const gradient = ctx.createLinearGradient(0, 0, 0, 180);
      gradient.addColorStop(0, 'rgba(0,212,255,0.3)');
      gradient.addColorStop(1, 'rgba(0,212,255,0)');
      new Chart(ctx, {
        type: 'line',
        data: {
          labels: window._sugarLabels,
          datasets: [{
            label: 'Sugar Level (mg/dL)',
            data: window._sugarData,
            borderColor: '#00d4ff',
            backgroundColor: gradient,
            borderWidth: 2,
            pointBackgroundColor: '#00d4ff',
            pointRadius: 5,
            tension: 0.4,
            fill: true
          }]
        },
        options: {
          responsive: true,
          plugins: {
            legend: { labels: { color: 'rgba(232,234,246,0.6)', font: { family: 'Exo 2' } } },
            tooltip: { backgroundColor: '#0f1535', titleColor: '#00d4ff', bodyColor: '#e8eaf6', borderColor: 'rgba(0,212,255,0.2)', borderWidth: 1 }
          },
          scales: {
            x: { ticks: { color: 'rgba(232,234,246,0.5)', maxRotation: 45, font:{size:10} }, grid: { color: 'rgba(255,255,255,0.04)' } },
            y: {
              ticks: { color: 'rgba(232,234,246,0.5)' },
              grid: { color: 'rgba(255,255,255,0.04)' },
              min: 50,
              annotations: {
                normal: { type:'line', yMin:100, yMax:100, borderColor:'rgba(0,245,160,0.4)', borderDash:[5,5] },
                pre: { type:'line', yMin:126, yMax:126, borderColor:'rgba(245,197,24,0.4)', borderDash:[5,5] }
              }
            }
          }
        }
      });
    };
    document.head.appendChild(script);
  }
}

// ── DRAG OVER UPLOAD ZONES ─────────────────────────────────
document.querySelectorAll('.upload-zone').forEach(zone => {
  zone.addEventListener('dragover', e => { e.preventDefault(); zone.style.borderColor = 'var(--cyan)'; zone.style.background = 'rgba(0,212,255,0.03)'; });
  zone.addEventListener('dragleave', () => { zone.style.borderColor = ''; zone.style.background = ''; });
  zone.addEventListener('drop', e => { e.preventDefault(); zone.style.borderColor = ''; zone.style.background = ''; const input = zone.querySelector('input[type=file]'); if (input && e.dataTransfer.files.length) { const dt = new DataTransfer(); dt.items.add(e.dataTransfer.files[0]); input.files = dt.files; input.dispatchEvent(new Event('change')); } });
});

// ── GAUGE ANIMATION ────────────────────────────────────────
const gaugeFill = document.getElementById('gaugeFill');
if (gaugeFill) {
  const target = gaugeFill.getAttribute('stroke-dasharray');
  gaugeFill.setAttribute('stroke-dasharray', '0 251.2');
  setTimeout(() => {
    gaugeFill.style.transition = 'stroke-dasharray 1.5s ease';
    gaugeFill.setAttribute('stroke-dasharray', target);
  }, 300);
}

// ── NAV ACTIVE STATE ───────────────────────────────────────
const currentPath = window.location.pathname;
document.querySelectorAll('.nav-link').forEach(link => {
  if (link.getAttribute('href') === currentPath) link.classList.add('active');
});
