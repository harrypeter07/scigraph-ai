function msElement(tag, value, className) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (value != null) element.textContent = value;
    return element;
}

function msSection(title, description) {
    const section = msElement('section', null, 'ms-sheet-section');
    section.append(msElement('h3', title));
    if (description) section.append(msElement('p', description, 'ms-subtext'));
    return section;
}

function msButton(text, action, className = 'ms-sheet-link') {
    const button = msElement('button', text, className);
    button.type = 'button';
    button.addEventListener('click', action);
    return button;
}

function msDisclosure(title) {
    const details = msElement('details', null, 'ms-sheet-details');
    details.append(msElement('summary', title));
    return details;
}

function msExternal(text, url) {
    if (!/^https?:\/\//i.test(url || '')) return msElement('strong', text);
    const link = msElement('a', text);
    link.href = url;
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    return link;
}

function msPercent(value) {
    return `${(100 * value).toFixed(1)}%`;
}

function msPageState(page) {
    if (page.status.endsWith('visual review')) return 'Visual observations';
    if (page.status.endsWith('excerpt verified')) return 'Detailed observations';
    if (page.words > 0) return 'Text available';
    return 'Needs a readable copy';
}

function msPassage(finding, withContext = false) {
    const passage = msElement('blockquote', null, 'ms-report-quote');
    const context = withContext ? finding.context : null;
    passage.append(context?.before || '', msElement('mark', finding.quote), context?.after || '');
    return passage;
}

function renderManuscriptSummary(report, openPage, openFindings, openNetwork) {
    const content = msElement('div', null, 'ms-result-stack');
    const summary = msSection('Review summary');
    const highlights = msElement('dl', null, 'ms-summary-highlights');
    const unit = report.unit_type === 'page' ? 'pages' : 'sections';
    const text = report.coverage.text;
    const visual = report.coverage.visual;
    const coverage = text + visual;
    const rows = [
        ['Manuscript coverage', `${coverage} of ${report.coverage.total} ${unit} readable${visual ? ` (${visual} reviewed visually)` : ''}`],
        ['Main strength', report.strengths?.[0] || 'No specific strength was identified in the material reviewed.'],
        ['First revision', report.findings?.[0] || 'No specific revision was identified in the material reviewed.']
    ];
    for (const [label, value] of rows) {
        const item = msElement('div');
        const detail = msElement('dd', value.finding || value);
        const page = report.pages.find(candidate => candidate.number === value.unit);
        if (page) detail.append(' ', msButton(page.label, () => openPage(page.number, value), 'ms-page-chip'));
        if (label === 'First revision' && value.action) {
            detail.append(msElement('p', value.action, 'ms-subtext'));
        }
        item.append(msElement('dt', label), detail);
        highlights.append(item);
    }
    summary.append(highlights, msButton('See all findings and supporting passages', openFindings));
    if (report.synthesis?.overview) {
        const assessment = msDisclosure('Read the full assessment');
        assessment.append(msElement('p', report.synthesis.overview, 'ms-assessment'));
        summary.append(assessment);
    }
    content.append(summary, renderCitationOutlook(report, openNetwork));
    if (report.limitations?.length) {
        const notice = msElement('aside', null, 'ms-report-notice');
        notice.append(msElement('strong', 'Review coverage'));
        for (const text of report.limitations) notice.append(msElement('p', text));
        content.append(notice);
    }
    return content;
}

function renderManuscriptFindings(report, openPage, openSource, pages) {
    const content = msElement('div', null, 'ms-result-stack');
    for (const [title, findings] of [
        ['What needs attention', report.findings ?? report.synthesis?.priorities],
        ['Strengths to preserve', report.strengths ?? report.synthesis?.strengths]
    ]) {
        if (!findings?.length) continue;
        const section = msSection(title);
        const cards = msElement('div', null, 'ms-finding-grid');
        for (const finding of findings) {
            const card = msElement('article', null, 'ms-finding-card');
            const page = report.pages.find(item => item.number === finding.unit);
            if (page) card.append(msButton(page.label, () => openPage(page.number, finding), 'ms-page-chip'));
            card.append(msElement('p', finding.finding, 'ms-finding-text'));
            if (finding.action) {
                const action = msElement('div', null, 'ms-next-step');
                action.append(msElement('strong', 'Next step'), msElement('p', finding.action));
                card.append(action);
            }
            if (finding.quote) {
                card.append(msPassage(finding));
            } else if (page?.status.endsWith('visual review')) {
                card.append(msElement('p', 'Observation from the page image.', 'ms-subtext'));
            }
            if (finding.literature_ids?.length) {
                const refs = msElement('div', null, 'ms-source-chips');
                for (const id of finding.literature_ids) refs.append(msButton(`Source ${id}`, () => openSource(id)));
                card.append(refs);
            }
            cards.append(card);
        }
        section.append(cards);
        content.append(section);
    }
    if (!(report.findings ?? report.synthesis?.priorities)?.length) {
        const section = msSection('What needs attention', 'No specific revisions were identified in the material reviewed.');
        section.append(msButton('Read page evidence', () => openPage(report.pages[0]?.number)));
        content.append(section);
    }
    content.append(pages);
    return content;
}

function createManuscriptPages(report, openMap) {
    const title = report.unit_type === 'page' ? 'Page evidence' : 'Section evidence';
    const section = msSection(title);
    const navigator = msElement('div', null, 'ms-page-numbers');
    navigator.setAttribute('role', 'group');
    navigator.setAttribute('aria-label', title);
    const reading = msElement('article', null, 'ms-reading-card');
    reading.id = 'manuscriptPageReading';
    reading.tabIndex = -1;
    reading.setAttribute('aria-live', 'polite');
    const buttons = new Map();
    const reportFindings = [...(report.findings || []), ...(report.strengths || [])];

    function select(number, focus = false, selectedFinding = null) {
        const page = report.pages.find(item => item.number === number);
        if (!page) return;
        for (const [key, button] of buttons) button.setAttribute('aria-pressed', String(key === number));
        reading.replaceChildren(msElement('h4', page.label),
            msElement('p', `${msPageState(page)} · ${page.words.toLocaleString()} words`, 'ms-subtext'));
        const findings = reportFindings.filter(item => item.unit === number);
        const passages = selectedFinding ? [selectedFinding, ...findings.filter(item => item !== selectedFinding)] : findings;
        for (const finding of passages) {
            const evidence = msElement('section', null, 'ms-page-passage');
            evidence.append(msElement('h5', finding.finding));
            if (finding.quote) evidence.append(msPassage(finding, true));
            if (finding.action) evidence.append(msElement('p', finding.action));
            reading.append(evidence);
        }
        if (page.summary && (page.words > 0 || page.status.endsWith('visual review'))
            && !passages.some(finding => finding.finding === page.summary)) {
            reading.append(msElement('p', page.summary));
        }
        if (page.excerpt && !passages.some(finding => finding.quote === page.excerpt)) {
            const excerpt = msDisclosure(page.status.endsWith('excerpt verified') ? 'Another excerpt from this page' : 'Opening text');
            excerpt.append(msElement('blockquote', page.excerpt, 'ms-report-quote'));
            reading.append(excerpt);
        }
        if (page.revision && !passages.some(finding => finding.action === page.revision)) {
            const action = msElement('div', null, 'ms-next-step');
            action.append(msElement('strong', 'Suggested revision'), msElement('p', page.revision));
            reading.append(action);
        }
        if (page.references) {
            const references = msElement('div', null, 'ms-next-step');
            references.append(msElement('strong', 'Bibliography evidence'),
                msElement('p', `${page.references.resolved} of ${page.references.detected} DOI records matched on this page.`),
                msButton('View cited works in the research map', openMap));
            reading.append(references);
        }
        if (focus) reading.focus({ preventScroll: true });
    }

    for (const page of report.pages) {
        const button = msButton(String(page.number), () => select(page.number), 'ms-page-number');
        button.setAttribute('aria-label', page.label);
        button.setAttribute('aria-controls', reading.id);
        button.classList.toggle('has-observations', /(?:excerpt verified|visual review)$/.test(page.status)
            || reportFindings.some(item => item.unit === page.number));
        buttons.set(page.number, button);
        navigator.append(button);
    }
    section.append(navigator, reading);
    if (report.rubric.length) {
        const checklist = msDisclosure('Optional writing checklist');
        const items = msElement('ul', null, 'ms-writing-checklist');
        for (const item of report.rubric) {
            const row = msElement('li');
            row.append(msElement('strong', item.area), msElement('p', item.action));
            items.append(row);
        }
        checklist.append(items);
        section.append(checklist);
    }
    select(report.pages[0]?.number);
    return {section, select};
}

function renderManuscriptSources(report, openPage) {
    const section = msSection('Literature sources', 'Bibliography matches come from the manuscript. Related works are candidates for further reading.');
    const list = msElement('div', null, 'ms-source-grid');
    if (!report.literature.length) section.append(msElement('p', 'No literature records were retrieved.'));
    for (const paper of report.literature) {
        const card = msElement('article', null, 'ms-source-card');
        card.id = `ms-literature-${paper.id}`;
        card.tabIndex = -1;
        card.append(msElement('p', [paper.id, paper.kind, paper.publication_year].filter(Boolean).join(' · '), 'ms-subtext'),
            msExternal(paper.title, paper.url),
            msElement('p', [paper.source, paper.citation_count != null ? `${paper.citation_count.toLocaleString()} indexed citations` : null]
                .filter(Boolean).join(' · '), 'ms-subtext'));
        const page = report.pages.find(item => item.number === paper.unit);
        if (page) card.append(msButton(page.label, () => openPage(page.number), 'ms-page-chip'));
        if (paper.abstract) {
            const abstract = msDisclosure('Read abstract excerpt');
            abstract.append(msElement('p', paper.abstract));
            card.append(abstract);
        }
        list.append(card);
    }
    section.append(list);
    return section;
}

function renderManuscriptMap(report, openPage, openSource) {
    const section = msSection('Research map', 'Trace citations to their pages and explore how indexed works connect to this draft.');
    const indexed = report.graph.neighbors || [];
    const resolved = new Map(report.literature.filter(row => row.kind === 'Bibliography DOI')
        .map(row => [(row.doi || '').toLowerCase().replace(/^https:\/\/doi\.org\//, ''), row]));
    const references = report.bibliography.references || [...resolved.entries()].map(([doi, row]) => ({doi, unit: row.unit}));
    const root = msElement('div', null, 'ms-map-root');
    root.append(msElement('span', 'Uploaded manuscript', 'ms-subtext'), msElement('strong', report.title || report.filename));
    const branches = msElement('div', null, 'ms-map-branches');
    const groups = [
        ['Cited in the draft', 'DOIs detected in the bibliography', references, ref => {
            const record = resolved.get(ref.doi);
            const node = msElement('div', null, 'ms-map-node');
            node.append(record
                ? msButton(record.title, () => openSource(record.id))
                : msExternal(ref.doi, `https://doi.org/${encodeURI(ref.doi)}`));
            const page = report.pages.find(item => item.number === ref.unit);
            if (page) node.append(msButton(page.label, () => openPage(page.number), 'ms-page-chip'));
            return node;
        }],
        ['Related literature', 'Candidate comparisons for further reading', report.literature.filter(row => row.kind !== 'Bibliography DOI'), row => {
            const node = msElement('div', null, 'ms-map-node');
            node.append(msButton(row.title, () => openSource(row.id)),
                msElement('span', [row.publication_year, row.source].filter(Boolean).join(' · '), 'ms-subtext'));
            return node;
        }],
        ['Citation graph', 'Indexed references and relevant topic neighbors', indexed, row => {
            const node = msElement('div', null, 'ms-map-node');
            const id = String(row.work_id || '').split('/').pop();
            const relationships = (row.relationships || [row.relationship])
                .map(value => value === 'reference' ? 'Indexed reference' : 'Topic neighbor');
            node.append(msExternal(row.title, /^W\d+$/.test(id) ? `https://openalex.org/${id}` : null),
                msElement('span', [...relationships, row.publication_year].filter(Boolean).join(' · '), 'ms-subtext'));
            return node;
        }]
    ];
    for (const [title, subtitle, rows, renderNode] of groups) {
        const group = msElement('section', null, 'ms-map-branch');
        group.append(msElement('h4', title), msElement('p', subtitle, 'ms-subtext'));
        if (!rows.length) group.append(msElement('p', 'No supported connections.', 'ms-map-empty'));
        for (const row of rows.slice(0, 4)) group.append(renderNode(row));
        if (rows.length > 4) {
            const more = msDisclosure(`Show ${rows.length - 4} more`);
            for (const row of rows.slice(4)) more.append(renderNode(row));
            group.append(more);
        }
        branches.append(group);
    }
    section.append(root, branches);
    if (report.graph.topic) section.append(msElement('p', `Topic shared by indexed neighbors: ${report.graph.topic}`, 'ms-subtext'));
    if (report.graph.inference_ran) section.append(msElement('p', 'The experimental graph comparison uses the indexed connections shown here.', 'ms-subtext'));
    return section;
}

function renderCitationOutlook(report, openNetwork) {
    const estimate = report.forecast;
    const section = msSection('Citation outlook');
    const card = msElement('div', null, 'ms-citation-card');
    section.append(card);
    const hasEstimate = estimate.status === 'experimental';
    const context = estimate.context || {};
    card.append(msElement('p', hasEstimate ? `${estimate.tier} estimated citation tier` : 'No estimate available', 'ms-citation-tier'),
        msElement('p', estimate.summary || 'There was not enough comparable citation evidence for an estimate.', 'ms-subtext'));
    const taxonomy = msElement('dl', null, 'ms-citation-context');
    for (const [label, value] of [['Research field', context.field || 'Unconfirmed'], ['Research topic', context.topic]]) {
        if (!value) continue;
        const item = msElement('div');
        item.append(msElement('dt', label), msElement('dd', value));
        taxonomy.append(item);
    }
    card.append(taxonomy);
    if (context.basis) card.append(msElement('p', context.basis, 'ms-subtext'));

    const tiers = msElement('div', null, 'ms-tier-grid');
    for (const [tier, threshold] of Object.entries(estimate.tiers || {})) {
        const item = msElement('div', null, 'ms-tier');
        item.append(msElement('strong', tier), msElement('span', threshold, 'ms-subtext'));
        const probability = estimate.probabilities?.[tier];
        if (probability != null) {
            item.append(msElement('span', msPercent(probability), 'ms-tier-score'));
        }
        tiers.append(item);
    }
    if (tiers.childElementCount) {
        card.append(msElement('h4', hasEstimate ? 'Model probabilities by citation tier' : 'How the citation tiers are defined'), tiers);
    }

    const cohort = estimate.reference_cohort;
    if (cohort) {
        card.append(msElement('p',
            `Historical reference · ${context.field}, ${cohort.year} (${cohort.papers.toLocaleString()} papers): `
            + `Lower under ${cohort.middle_min.toLocaleString()} citations, Middle ${cohort.middle_min.toLocaleString()}–${(cohort.top_min - 1).toLocaleString()}, Top ${cohort.top_min.toLocaleString()} or more.`,
            'ms-cohort-reference'),
            msElement('p', 'Counts are for years 3–5 after publication. Each field and publication year has its own cutoffs.', 'ms-subtext'));
    }
    if (estimate.graph_probabilities || estimate.evaluation) {
        const details = msDisclosure('Research graph comparison and benchmark');
        for (const [tier, value] of Object.entries(estimate.graph_probabilities || {})) {
            const row = msElement('div', null, 'ms-bar-row');
            const bar = msElement('progress');
            bar.max = 1;
            bar.value = value;
            bar.setAttribute('aria-label', `${tier} citation tier`);
            row.append(msElement('span', tier), bar, msElement('strong', msPercent(value)));
            details.append(row);
        }
        const evaluation = estimate.evaluation;
        if (evaluation) {
            details.append(msElement('p',
                `Published ${evaluation.test_year} benchmark (${evaluation.covered_count.toLocaleString()} papers with model coverage): `
                + `title-based model ${msPercent(evaluation.title_only.accuracy)}, graph model ${msPercent(evaluation.heterogeneous_graph.accuracy)}, `
                + `most common tier ${msPercent(evaluation.majority_accuracy)}. Accuracy for unpublished drafts is unknown.`, 'ms-subtext'));
        }
        card.append(details);
    }
    card.append(msButton('Explore citation graph', openNetwork));
    return section;
}

function renderManuscript(report, results) {
    const sheet = msElement('article', null, 'ms-report-sheet');
    const header = msElement('header', null, 'ms-report-header');
    const title = msElement('div', null, 'ms-report-title');
    title.append(msElement('p', 'Manuscript report', 'ms-report-kicker'),
        msElement('h2', report.title || report.filename),
        msElement('p', `${report.filename} · ${report.created_at}`, 'ms-subtext'));
    const actions = msElement('div', null, 'ms-report-actions');
    const download = msElement('a', 'Download PDF', 'ms-report-download');
    const bytes = Uint8Array.from(atob(report.pdf_base64), char => char.charCodeAt(0));
    download.href = URL.createObjectURL(new Blob([bytes], {type: 'application/pdf'}));
    download.download = `${report.filename.replace(/\.(pdf|docx)$/i, '')}-review.pdf`;
    const previous = results.querySelector('a[download]');
    if (previous) URL.revokeObjectURL(previous.href);
    actions.setAttribute('aria-label', 'Manuscript report actions');
    actions.append(msButton('Review another file', () => document.getElementById('manuscriptFile').click(), 'ms-toolbar-button'), download);
    header.append(title);

    const counts = msElement('dl', null, 'ms-report-counts');
    for (const [label, value] of [
        ['Strengths', report.strengths?.length ?? 0],
        ['Revision findings', report.findings?.length ?? 0],
    ]) {
        const cell = msElement('div', null, 'ms-report-count');
        cell.append(msElement('dt', label), msElement('dd', value));
        counts.append(cell);
    }
    const tabs = msElement('div', null, 'ms-report-tabs');
    tabs.setAttribute('role', 'tablist');
    tabs.setAttribute('aria-label', 'Report sections');
    const entries = [];
    function show(id, focus = false) {
        for (const entry of entries) {
            const active = entry.id === id;
            entry.button.setAttribute('aria-selected', String(active));
            entry.button.tabIndex = active ? 0 : -1;
            entry.panel.hidden = !active;
            if (active && focus) entry.button.focus();
        }
        if (id === 'research') network.mount();
    }
    const pages = createManuscriptPages(report, () => {
        show('research', true);
        document.querySelector('.ms-map-root')?.scrollIntoView({block: 'center'});
    });
    function openPage(number, finding = null) {
        show('evidence');
        pages.select(number, true, finding);
        document.getElementById('manuscriptPageReading')?.scrollIntoView({block: 'start'});
    }
    function openSource(id) {
        show('research');
        const card = document.getElementById(`ms-literature-${id}`);
        card?.focus({ preventScroll: true });
        card?.scrollIntoView({block: 'nearest'});
    }
    const sources = renderManuscriptSources(report, openPage);
    const network = renderManuscriptNetwork(report, openPage, openSource);
    function openNetwork() {
        show('research');
        network.section.querySelector('h3').focus({preventScroll: true});
        network.section.scrollIntoView({block: 'start'});
    }
    const research = msElement('div', null, 'ms-result-stack');
    research.append(msElement('p', `${report.bibliography.doi_records_shown} of ${report.bibliography.dois_detected} bibliography DOIs matched · ${report.literature.length} literature records`, 'ms-subtext'),
        network.section, renderManuscriptMap(report, openPage, openSource), sources);
    if (report.research_notes?.length) {
        const notes = msDisclosure('How to interpret the evidence');
        for (const text of report.research_notes) notes.append(msElement('p', text));
        research.append(notes);
    }
    header.append(counts);
    sheet.append(header, tabs);
    for (const [id, label, content] of [
        ['overview', 'Summary', renderManuscriptSummary(report, openPage, () => {
            show('evidence', true);
            tabs.scrollIntoView({block: 'start'});
        }, openNetwork)],
        ['evidence', 'Manuscript evidence', renderManuscriptFindings(report, openPage, openSource, pages.section)],
        ['research', 'Related research', research]
    ]) {
        const button = msButton(label, () => show(id), 'ms-report-tab');
        const panel = msElement('div', null, 'ms-report-tabpanel');
        button.id = `ms-tab-${id}`;
        panel.id = `ms-panel-${id}`;
        button.setAttribute('role', 'tab');
        button.setAttribute('aria-controls', panel.id);
        panel.setAttribute('role', 'tabpanel');
        panel.setAttribute('aria-labelledby', button.id);
        panel.tabIndex = 0;
        panel.append(content);
        tabs.append(button);
        sheet.append(panel);
        entries.push({id, button, panel});
    }
    tabs.addEventListener('keydown', event => {
        const active = entries.findIndex(entry => entry.button === event.target);
        if (active < 0) return;
        const targets = {ArrowLeft: active - 1, ArrowRight: active + 1, Home: 0, End: entries.length - 1};
        if (!Object.hasOwn(targets, event.key)) return;
        event.preventDefault();
        show(entries[(targets[event.key] + entries.length) % entries.length].id, true);
    });
    show('overview');
    results.querySelector('.ms-network-canvas')?._cy?.destroy();
    results.replaceChildren(actions, sheet);
    results.hidden = false;
    results.scrollIntoView({block: 'start'});
}
