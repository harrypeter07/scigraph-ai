function initializeManuscript() {
    const form = document.getElementById('manuscriptForm');
    if (!form) return;
    const fileInput = document.getElementById('manuscriptFile');
    const titleInput = document.getElementById('manuscriptTitle');
    const dropZone = document.getElementById('manuscriptDropzone');
    const fileName = document.getElementById('manuscriptFileName');
    const live = document.getElementById('manuscriptLive');
    const mode = document.getElementById('manuscriptMode');
    const modeHelp = document.getElementById('manuscriptModeHelp');
    const reviewProgress = initializeManuscriptProgress(document.getElementById('manuscriptProgress'));
    const cancel = document.getElementById('manuscriptCancel');
    const button = document.getElementById('manuscriptAnalyze');
    const status = document.getElementById('manuscriptStatus');
    const results = document.getElementById('manuscriptResults');
    const disclosure = document.getElementById('manuscriptDisclosure');
    const methodPreference = 'scigraph-manuscript-method';
    const literaturePreference = 'scigraph-manuscript-live';
    let file = null;
    let controller;
    let lastReview;

    function updateMethodHelp() {
        modeHelp.textContent = manuscriptModes[mode.value];
        disclosure.hidden = mode.value === 'current';
    }
    function updateReviewStatus() {
        if (!lastReview) return;
        const changed = mode.value !== lastReview.mode || live.checked !== lastReview.live;
        setStatus(changed ? 'Select Analyze manuscript to apply your settings to this file.' : 'Report ready.');
    }
    try {
        const saved = localStorage.getItem(methodPreference);
        if (Object.hasOwn(manuscriptModes, saved)) mode.value = saved;
        else if (localStorage.getItem('scigraph-manuscript-mode') === 'llm') mode.value = 'llm';
        live.checked = localStorage.getItem(literaturePreference) !== 'false';
    } catch {}
    updateMethodHelp();
    mode.addEventListener('change', () => {
        updateMethodHelp();
        try { localStorage.setItem(methodPreference, mode.value); } catch {}
        updateReviewStatus();
    });
    live.addEventListener('change', () => {
        try { localStorage.setItem(literaturePreference, String(live.checked)); } catch {}
        updateReviewStatus();
    });
    cancel.addEventListener('click', () => controller?.abort());

    function setStatus(message, error = false) {
        status.textContent = message;
        status.classList.toggle('is-error', error);
    }

    function selectFile(selected) {
        file = selected;
        fileName.textContent = selected?.name || 'Choose a file or drag it here';
        setStatus('');
        if (selected && !results.hidden) {
            form.scrollIntoView({block: 'start'});
            button.focus({preventScroll: true});
        }
    }

    fileInput.addEventListener('change', () => selectFile(fileInput.files[0]));
    dropZone.addEventListener('dragover', event => {
        event.preventDefault();
        if (!button.disabled) dropZone.classList.add('is-over');
    });
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('is-over'));
    dropZone.addEventListener('drop', event => {
        event.preventDefault();
        dropZone.classList.remove('is-over');
        if (!button.disabled) selectFile(event.dataTransfer.files[0]);
    });
    form.addEventListener('submit', async event => {
        event.preventDefault();
        if (button.disabled) return;
        if (!file || !/\.(pdf|docx)$/i.test(file.name)) {
            setStatus('Choose a PDF or Word .docx file.', true);
            fileInput.focus();
            return;
        }
        if (file.size > 12 * 1024 * 1024) {
            setStatus('Choose a file smaller than 12 MB.', true);
            return;
        }
        button.disabled = fileInput.disabled = mode.disabled = live.disabled = titleInput.disabled = true;
        controller = new AbortController();
        form.classList.add('ms-pending');
        results.hidden = true;
        setStatus('');
        reviewProgress.start(/\.docx$/i.test(file.name) ? 'sections' : 'pages');
        try {
            const response = await fetch(`/api/v1/manuscripts/analyze/stream?live=${live.checked}&mode=${mode.value}`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/octet-stream', 'X-Filename': encodeURIComponent(file.name),
                    'X-Manuscript-Title': encodeURIComponent(titleInput.value.trim()) },
                body: file,
                signal: controller.signal
            });
            if (!response.ok) {
                const error = await response.json().catch(() => ({}));
                throw new Error(typeof error.detail === 'string' ? error.detail : 'The review could not start.');
            }
            const payload = await readManuscriptEvents(response, reviewProgress.update);
            renderManuscript(payload, results);
            lastReview = {mode: payload.review_mode, live: live.checked};
            setStatus('Report ready.');
        } catch (error) {
            setStatus(error.name === 'AbortError' ? 'Review canceled.' : (error.message || 'The manuscript could not be reviewed.'), error.name !== 'AbortError');
        } finally {
            button.disabled = fileInput.disabled = mode.disabled = live.disabled = titleInput.disabled = false;
            form.classList.remove('ms-pending');
            reviewProgress.stop();
            controller = undefined;
        }
    });
}
const manuscriptModes = {
    current: 'Checks extracted text for specific issues and runs the citation forecast when there is enough evidence. Manuscript pages stay on the SciGraph server.',
    hybrid: 'Combines a page-by-page critique with the trained citation forecast. Manuscript content is sent to an external LLM service for review.',
    llm: 'Reviews the draft’s reasoning and writing without running the citation model. Manuscript content is sent to an external LLM service for review.'
};

const manuscriptProgressStages = {
    upload: {step: 0, label: 'Uploading manuscript', detail: 'Sending your file to the review service.'},
    extract: {step: 0, label: 'Reading manuscript', detail: 'Extracting the text from your file.'},
    checklist: {step: 1, label: 'Checking manuscript structure', detail: 'Looking at the organization and content of the draft.'},
    graph: {step: 1, label: 'Checking the research graph', detail: 'Looking for indexed references and related papers.'},
    literature: {step: 1, label: 'Looking up literature', detail: 'Checking references and searching for related research.'},
    llm: {step: 1, label: 'Analyzing manuscript evidence', detail: 'Examining the manuscript in batches.'},
    synthesis: {step: 2, label: 'Writing the assessment', detail: 'Combining the findings and suggested revisions.'},
    export: {step: 2, label: 'Preparing the PDF report', detail: 'Formatting the results for download.'},
};

function initializeManuscriptProgress(panel) {
    const stageLabel = panel.querySelector('#manuscriptProgressStage');
    const detail = panel.querySelector('#manuscriptProgressDetail');
    const meter = panel.querySelector('#manuscriptProgressBar');
    const steps = panel.querySelectorAll('.ms-progress-steps li');
    const connection = panel.querySelector('#manuscriptProgressConnection');
    const elapsed = panel.querySelector('#manuscriptProgressElapsed');
    let started;
    let lastSignal;
    let clock;
    let unitName;

    function displayStage(stage, completed, total) {
        const phase = manuscriptProgressStages[stage];
        if (!phase) return;
        const measured = Number.isInteger(total) && total > 0 && Number.isInteger(completed);
        if (measured) {
            meter.max = total;
            meter.value = completed;
            panel.style.setProperty('--review-progress', `${100 * meter.position}%`);
        } else {
            meter.removeAttribute('value');
        }
        panel.dataset.track = measured && completed > 0 ? 'measured' : 'waiting';
        stageLabel.textContent = phase.label;
        const note = stage === 'llm' && completed < total ? ' Updates arrive as batches finish.' : '';
        detail.textContent = measured
            ? `${completed} of ${total} ${total === 1 ? unitName.slice(0, -1) : unitName} ${stage === 'extract' ? 'read' : 'processed'}.${note}`
            : phase.detail;

        steps.forEach((item, index) => {
            item.dataset.state = index < phase.step ? 'complete' : index === phase.step ? 'active' : 'pending';
            if (index === phase.step) item.setAttribute('aria-current', 'step');
            else item.removeAttribute('aria-current');
        });
    }

    function displayActivity() {
        const now = performance.now();
        const seconds = Math.floor((now - started) / 1000);
        elapsed.textContent = `Elapsed ${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
        if (lastSignal === undefined) {
            connection.textContent = 'Connecting to review service';
        } else {
            connection.textContent = now - lastSignal < 18000 ? 'Server responding' : 'Waiting for a server update';
        }
    }

    return {
        start(units) {
            unitName = units;
            started = performance.now();
            lastSignal = undefined;
            displayStage('upload');
            displayActivity();
            panel.hidden = false;
            panel.scrollIntoView({block: 'nearest'});
            clock = window.setInterval(displayActivity, 1000);
        },
        update(event) {
            lastSignal = performance.now();
            if (event.type === 'progress') displayStage(event.stage, event.completed, event.total);
            displayActivity();
        },
        stop() {
            window.clearInterval(clock);
            panel.hidden = true;
        },
    };
}

async function readManuscriptEvents(response, onUpdate) {
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = '';
    let report;
    try {
        while (true) {
            const { value, done } = await reader.read();
            if (done) {
                if (report) return report;
                throw new Error('The review ended before a report was returned.');
            }
            buffer += value;
            let newline;
            while ((newline = buffer.indexOf('\n')) !== -1) {
                const event = JSON.parse(buffer.slice(0, newline));
                buffer = buffer.slice(newline + 1);
                if (event.type === 'progress' || event.type === 'heartbeat') onUpdate(event);
                if (event.type === 'error') throw new Error(event.detail);
                if (event.type === 'report') report = event.report;
            }
        }
    } finally {
        await reader.cancel().catch(() => {});
        reader.releaseLock();
    }
}
