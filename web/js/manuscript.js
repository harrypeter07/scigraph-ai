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
    const progress = document.getElementById('manuscriptProgress');
    const progressBar = document.getElementById('manuscriptProgressBar');
    const cancel = document.getElementById('manuscriptCancel');
    const button = document.getElementById('manuscriptAnalyze');
    const status = document.getElementById('manuscriptStatus');
    const results = document.getElementById('manuscriptResults');
    const settings = document.getElementById('manuscriptSettings');
    let file = null;
    let controller;
    let lastReportMode;

    function saveMode() {
        modeHelp.textContent = manuscriptModes[mode.value];
        try { localStorage.setItem('scigraph-manuscript-mode', mode.value); } catch {}
    }
    function openSettings() {
        settings.open = true;
        settings.scrollIntoView({block: 'center'});
        mode.focus({preventScroll: true});
    }
    try {
        const saved = localStorage.getItem('scigraph-manuscript-mode');
        if (Object.hasOwn(manuscriptModes, saved)) mode.value = saved;
    } catch {}
    saveMode();
    mode.addEventListener('change', () => {
        saveMode();
        if (lastReportMode) setStatus(mode.value === lastReportMode ? 'Report ready.' : 'Select Analyze manuscript to apply this method to your file.');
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
        progress.hidden = false;
        progressBar.removeAttribute('value');
        setStatus('Uploading manuscript…');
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
            const payload = await readManuscriptEvents(response, event => {
                const stages = {
                    extract: 'Extracting manuscript text', checklist: 'Checking manuscript structure',
                    graph: 'Checking the research graph', literature: 'Looking up literature',
                    llm: 'Reviewing manuscript evidence', synthesis: 'Writing the manuscript assessment',
                    export: 'Preparing the PDF report'
                };
                const measured = event.total > 0;
                if (measured) {
                    progressBar.max = event.total;
                    progressBar.value = event.completed;
                } else {
                    progressBar.removeAttribute('value');
                }
                setStatus(stages[event.stage] + (measured ? ` · ${event.completed} / ${event.total}` : '…'));
            });
            lastReportMode = payload.review_mode;
            renderManuscript(payload, results, openSettings);
            setStatus('Report ready.');
        } catch (error) {
            setStatus(error.name === 'AbortError' ? 'Review canceled.' : (error.message || 'The manuscript could not be reviewed.'), error.name !== 'AbortError');
        } finally {
            button.disabled = fileInput.disabled = mode.disabled = live.disabled = titleInput.disabled = false;
            form.classList.remove('ms-pending');
            progress.hidden = true;
            controller = undefined;
        }
    });
}
const manuscriptModes = {
    current: 'Checks extracted text for specific issues and runs the citation forecast when there is enough evidence. Manuscript pages stay on the SciGraph server.',
    hybrid: 'Combines a page-by-page critique with the trained citation forecast. Manuscript content is sent to an external LLM service for review.',
    llm: 'Reviews the draft’s reasoning and writing without running the citation model. Manuscript content is sent to an external LLM service for review.'
};


async function readManuscriptEvents(response, onProgress) {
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
                if (event.type === 'progress') onProgress(event);
                if (event.type === 'error') throw new Error(event.detail);
                if (event.type === 'report') report = event.report;
            }
        }
    } finally {
        await reader.cancel().catch(() => {});
        reader.releaseLock();
    }
}
