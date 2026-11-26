function msElement(tag, value, className) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (value !== undefined && value !== null) element.textContent = value;
    return element;
}

function msPanel(title) {
    const panel = msElement('section', null, 'ms-panel');
    panel.append(msElement('h2', title));
    return panel;
}

function msPercent(value) {
    return `${(100 * value).toFixed(1)}%`;
}

function msProbabilities(parent, probabilities) {
    for (const [name, value] of Object.entries(probabilities)) {
        const row = msElement('div', null, 'ms-bar-row');
        const bar = msElement('progress');
        bar.max = 1;
        bar.value = value;
        bar.setAttribute('aria-label', `${name} citation tier`);
        row.append(msElement('span', name), bar, msElement('strong', msPercent(value)));
        parent.append(row);
    }
}

function msDetail(label) {
    const detail = msElement('details', null, 'ms-detail');
    detail.append(msElement('summary', label));
    return detail;
}

function renderManuscript(report, results) {
    const header = msElement('header', null, 'ms-report-header');
    const titleGroup = msElement('div');
    titleGroup.append(msElement('p', 'Manuscript report'), msElement('h2', report.title || report.filename));
    const download = msElement('a', 'Download report (PDF)', 'ms-button');
    const bytes = Uint8Array.from(atob(report.pdf_base64), character => character.charCodeAt(0));
    download.href = URL.createObjectURL(new Blob([bytes], { type: 'application/pdf' }));
    download.download = 'scigraph-manuscript-report.pdf';
    const previous = results.querySelector('a[download]');
    if (previous) URL.revokeObjectURL(previous.href);
    header.append(titleGroup, download);

    const grid = msElement('div', null, 'ms-report-grid');
    const left = msElement('div', null, 'ms-stack');
    const right = msElement('div', null, 'ms-stack');
    const review = msPanel('What to improve');
    review.append(msElement('p', report.synthesis
        ? 'Gemini-assisted suggestions cite manuscript passages. Verify each interpretation before applying it; this is not an acceptance decision.'
        : 'The local checklist detects text cues only. It is not a scientific-quality score. Turn on Gemini for page-level review.', 'ms-muted'));
    if (report.synthesis) {
        review.append(msElement('p', report.synthesis.overview));
        for (const [caption, findings] of [
            ['Priority revisions', report.synthesis.priorities], ['Strengths', report.synthesis.strengths]
        ]) {
            if (!findings.length) continue;
            const group = msDetail(caption);
            group.open = true;
            for (const finding of findings) {
                group.append(msElement('p', finding.finding), msElement('blockquote', finding.quote, 'ms-evidence'));
                const attribution = msElement('p', report.pages[finding.unit - 1].label, 'ms-meta');
                for (const id of finding.literature_ids) {
                    const link = msElement('a', id);
                    link.href = `#ms-literature-${id}`;
                    attribution.append(document.createTextNode(' · '), link);
                }
                group.append(attribution, msElement('p', finding.action));
            }
            review.append(group);
        }
    }
    for (const item of report.rubric) {
        const detail = msDetail(item.area);
        detail.append(msElement('p', item.action));
        if (item.unit) {
            detail.append(msElement('p', `${item.status} · ${report.pages[item.unit - 1].label}`, 'ms-meta'));
            detail.append(msElement('blockquote', item.quote, 'ms-evidence'));
        } else {
            detail.append(msElement('p', item.status, 'ms-meta'));
        }
        review.append(detail);
    }
    left.append(review);

    const coverage = msPanel('Page & section coverage');
    coverage.append(msElement('p', `${report.coverage.text} of ${report.coverage.total} ${report.unit_type}s with extracted text · ${report.coverage.gemini} reviewed by Gemini`, 'ms-muted'));
    for (const page of report.pages) {
        const detail = msDetail(page.label);
        detail.append(msElement('p', `${page.status} · ${page.words.toLocaleString()} words`, 'ms-meta'));
        detail.append(msElement('p', page.summary));
        if (page.excerpt) detail.append(msElement('blockquote', page.excerpt, 'ms-evidence'));
        if (page.revision) detail.append(msElement('p', page.revision));
        coverage.append(detail);
    }
    left.append(coverage);

    const forecast = msPanel('Five-year citation outlook');
    const model = report.forecast;
    forecast.append(msElement('p', 'Experimental citation-tier estimate from title and indexed metadata. It does not score research quality or acceptance; accuracy for a new draft is unknown.', 'ms-muted'));
    if (model.status === 'experimental') {
        forecast.append(msElement('p', `${model.tier} citation tier`, 'ms-estimate'));
        forecast.append(msElement('p', model.model, 'ms-meta'));
        msProbabilities(forecast, model.probabilities);
        if (model.evaluation) {
            forecast.append(msElement('p',
                `2020 test accuracy: title-only ${msPercent(model.evaluation.title_only.accuracy)}, majority ${msPercent(model.evaluation.majority_accuracy)}, GraphSAGE ${msPercent(model.evaluation.heterogeneous_graph.accuracy)}. Accuracy for a new draft is unknown.`,
                'ms-meta'));
        }
    } else {
        forecast.append(msElement('p', 'Insufficient comparable evidence for an estimate.', 'ms-estimate'));
    }
    if (model.evaluation) {
        const evidence = msDetail('Model performance and graph estimate');
        const evaluation = model.evaluation;
        evidence.append(msElement('p', `2020 historical evaluation covered ${evaluation.covered_count.toLocaleString()} of ${evaluation.test_count.toLocaleString()} papers. New-draft accuracy is unmeasured.`));
        evidence.append(msElement('p', `Accuracy · title-only ${msPercent(evaluation.title_only.accuracy)} · GraphSAGE ${msPercent(evaluation.heterogeneous_graph.accuracy)} · majority baseline ${msPercent(evaluation.majority_accuracy)}`, 'ms-meta'));
        if (model.graph_probabilities) {
            evidence.append(msElement('p', 'Experimental GraphSAGE probabilities'));
            msProbabilities(evidence, model.graph_probabilities);
        }
        forecast.append(evidence);
    }
    right.append(forecast);

    const literature = msPanel('Literature & graph evidence');
    literature.append(msElement('p', 'DOI matches are works cited in the manuscript. Related-work matches are retrieval candidates, not proof that the draft cites or agrees with them.', 'ms-muted'));
    const graph = msElement('div', null, 'ms-graph-strip');
    graph.append(
        msElement('span', `${report.graph.reference_neighbors.length} indexed citation neighbors`),
        msElement('span', `${report.graph.topic_neighbors.length} topic neighbors`)
    );
    if (report.graph.topic) graph.append(msElement('span', report.graph.topic));
    literature.append(graph);
    literature.append(msElement('p', `${report.bibliography.doi_records_shown} of ${report.bibliography.dois_detected} bibliography DOIs have a record in this report.`, 'ms-meta'));
    const papers = msElement('ul', null, 'ms-papers');
    for (const paper of report.literature) {
        const item = msElement('li');
        item.id = `ms-literature-${paper.id}`;
        const label = msElement(paper.url ? 'a' : 'strong', `${paper.id} · ${paper.title}`);
        if (paper.url) {
            label.href = paper.url;
            label.target = '_blank';
            label.rel = 'noopener noreferrer';
        }
        const meta = [paper.kind, paper.publication_year, paper.source];
        if (paper.unit) meta.push(report.pages[paper.unit - 1].label);
        if (paper.citation_count != null) meta.push(`${paper.citation_count.toLocaleString()} indexed citations`);
        item.append(label, msElement('p', meta.filter(Boolean).join(' · '), 'ms-meta'));
        if (paper.abstract) {
            const abstract = paper.abstract.trim();
            item.append(msElement('p', `${abstract.slice(0, 480)}${abstract.length > 480 ? '…' : ''}`, 'ms-abstract'));
        }
        papers.append(item);
    }
    if (!papers.children.length) {
        literature.append(msElement('p', 'No matching works found. Check the manuscript title or try live literature search.', 'ms-muted'));
    } else {
        literature.append(papers);
    }
    right.append(literature);
    const sources = msPanel('Coverage & limitations');
    sources.classList.add('ms-full');
    for (const [name, status] of Object.entries(report.providers)) {
        sources.append(msElement('p', `${name} · ${status}`, 'ms-meta'));
    }
    for (const note of report.notes) sources.append(msElement('p', note, 'ms-meta'));
    grid.append(left, right, sources);
    results.replaceChildren(header, grid);
    results.hidden = false;
    results.scrollIntoView({ block: 'start' });
}

function initializeManuscript() {
    const form = document.getElementById('manuscriptForm');
    if (!form) return;
    const fileInput = document.getElementById('manuscriptFile');
    const titleInput = document.getElementById('manuscriptTitle');
    const dropZone = document.getElementById('manuscriptDropzone');
    const fileName = document.getElementById('manuscriptFileName');
    const live = document.getElementById('manuscriptLive');
    const gemini = document.getElementById('manuscriptGemini');
    const button = document.getElementById('manuscriptAnalyze');
    const status = document.getElementById('manuscriptStatus');
    const results = document.getElementById('manuscriptResults');
    let file = null;

    function setStatus(message, error = false) {
        status.textContent = message;
        status.classList.toggle('is-error', error);
    }

    function selectFile(selected) {
        file = selected;
        fileName.textContent = selected?.name || 'Choose a file or drag it here';
        setStatus('');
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
        button.disabled = fileInput.disabled = true;
        form.classList.add('ms-pending');
        results.hidden = true;
        setStatus(gemini.checked ? 'Reviewing manuscript pages. Long documents can take a few minutes…' : 'Extracting text and checking research evidence…');
        try {
            const response = await fetch(`/api/v1/manuscripts/analyze?live=${live.checked}&gemini=${gemini.checked}`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/octet-stream', 'X-Filename': encodeURIComponent(file.name),
                    'X-Manuscript-Title': encodeURIComponent(titleInput.value.trim()) },
                body: file
            });
            const payload = await response.json().catch(() => ({}));
            if (!response.ok) throw new Error(typeof payload.detail === 'string' ? payload.detail : 'The review service could not finish this request.');
            renderManuscript(payload, results);
            setStatus('Report ready.');
        } catch (error) {
            setStatus(error.message || 'The manuscript could not be reviewed.', true);
        } finally {
            button.disabled = fileInput.disabled = false;
            form.classList.remove('ms-pending');
        }
    });
}
