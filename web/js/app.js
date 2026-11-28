// SciGraph 2.4 PRO - Main Application Bootstrap & View Orchestrator

async function loadViewTemplates() {
    const viewList = [
        'manuscript.html',
        'predictor.html',
        'teacher_verify.html',
        'verify_lab.html',
        'audit.html',
        'benchmarks.html',
        'compare.html',
        'topic_feasibility.html',
        'settings.html'
    ];
    
    const container = document.getElementById('viewsContainer');
    if (!container) return;
    
    try {
        const responses = await Promise.all(
            viewList.map(async (v) => {
                const version = v === 'manuscript.html' ? 'workspace4' : 'workspace1';
                let res = await fetch(`/views/${v}?v=${version}`);
                if (!res.ok) {
                    res = await fetch(`/static/views/${v}?v=${version}`);
                }
                if (!res.ok) throw new Error(`HTTP ${res.status} fetching view ${v}`);
                return res.text();
            })
        );
        container.innerHTML = responses.join('\n');
        
        // Render any KaTeX math in the loaded views if auto-render is available
        if (typeof renderMathInElement === 'function') {
            renderMathInElement(container, {
                delimiters: [
                    {left: '$$', right: '$$', display: true},
                    {left: '$', right: '$', display: false}
                ],
                throwOnError: false
            });
        }
    } catch (err) {
        console.error('Failed to load view templates:', err);
        container.innerHTML = `<div style="padding: 2rem; color: var(--destructive-red); font-family: var(--font-mono);">Failed to load application views: ${err.message}</div>`;
    }
}

function prepareWorkspaceTables() {
    for (const table of document.querySelectorAll('#viewsContainer table')) {
        const panel = table.closest('.editorial-panel, .editorial-card, .evidence-section, .view-pane');
        const title = panel?.querySelector('h1, h2, h3')?.textContent.trim() || 'Results';
        let scroll = table.closest('.data-table-wrap, .workspace-table-scroll');
        if (!scroll) {
            scroll = document.createElement('div');
            scroll.className = 'workspace-table-scroll';
            table.before(scroll);
            scroll.append(table);
        }
        scroll.dataset.scrollTable = '';
        scroll.setAttribute('role', 'region');
        scroll.setAttribute('aria-label', title + ' table');
        if (table.tHead?.rows[0]?.cells.length >= 5) {
            table.classList.add('wide-table');
            const hint = document.createElement('p');
            hint.className = 'table-scroll-hint';
            hint.textContent = 'Scroll to see all columns.';
            scroll.before(hint);
        }
        const update = () => {
            if (scroll.scrollWidth > scroll.clientWidth) scroll.tabIndex = 0;
            else scroll.removeAttribute('tabindex');
        };
        const observer = new ResizeObserver(update);
        observer.observe(scroll);
        observer.observe(table);
    }
}

window.addEventListener('DOMContentLoaded', async () => {
    // 1. Asynchronously load all modular view templates into the workspace container
    await loadViewTemplates();
    prepareWorkspaceTables();
    initializeManuscript();
    if (typeof loadForecastEvidence === 'function') loadForecastEvidence();
    document.getElementById('paperInput')?.addEventListener('keydown', event => { if (event.key === 'Enter') runPrediction(); });
    
    // 2. Standby on initial view (do not load data prior to user action)
    // User initiates analysis via 'Generate Forecast' or preset selection
    
    // 3. Preload background corpus and audit scoreboard
    if (typeof loadTeacherCorpus === 'function') {
        loadTeacherCorpus();
    }
    if (typeof loadTeacherScoreboardAndFooter === 'function') {
        loadTeacherScoreboardAndFooter();
    }
});
