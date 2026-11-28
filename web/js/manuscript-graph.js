const manuscriptGraphRelations = {
    reference: {label: 'Cited reference', color: '#ac6924', background: '#f9ebd8', line: 'solid'},
    topic: {label: 'Topic neighbor', color: '#3869a3', background: '#e8f0fa', line: 'dashed'},
    related: {label: 'Related literature', color: '#626878', background: '#eef0f5', line: 'dotted'},
};

function manuscriptGraphRecords(report) {
    const doiKey = value => (value || '').toLowerCase().replace(/^https:\/\/doi\.org\//, '');
    const workKey = value => String(value || '').split('/').pop();
    const references = new Map((report.bibliography.references || []).map(ref => [doiKey(ref.doi), ref]));
    const literatureByDoi = new Map(report.literature.filter(row => row.doi).map(row => [doiKey(row.doi), row]));
    const literatureByWork = new Map(report.literature.filter(row => row.work_id).map(row => [workKey(row.work_id), row]));

    const indexed = report.graph.neighbors || [];
    if (indexed.length) {
        return indexed.map(row => {
            const doi = doiKey(row.doi);
            const work = workKey(row.work_id);
            const source = literatureByWork.get(work) || literatureByDoi.get(doi);
            return {
                title: row.title || doi || work,
                year: row.publication_year,
                relations: (row.relationships || [row.relationship]).filter(kind => kind === 'reference' || kind === 'topic'),
                graphInput: row.used_for_inference,
                page: references.get(doi)?.unit,
                source: source?.id,
                url: /^W\d+$/.test(work) ? `https://openalex.org/${work}` : source?.url,
            };
        });
    }

    const cited = [...references].map(([doi, ref]) => {
        const source = literatureByDoi.get(doi);
        return {
            title: source?.title || doi,
            year: source?.publication_year,
            relations: ['reference'],
            page: ref.unit,
            source: source?.id,
            url: source?.url || `https://doi.org/${encodeURI(doi)}`,
        };
    });
    const related = report.literature.filter(row => row.kind !== 'Bibliography DOI').map(row => ({
        title: row.title,
        year: row.publication_year,
        relations: ['related'],
        source: row.id,
        url: row.url,
    }));
    return [...cited, ...related];
}

function renderManuscriptNetwork(report, openPage, openSource) {
    const records = manuscriptGraphRecords(report);
    const ran = report.graph.inference_ran;
    const served = report.forecast.model === 'Heterogeneous GraphSAGE';
    const section = msSection('Interactive citation graph', ran
        ? (served
            ? 'HeteroGraphSAGE used the indexed connections below for this citation outlook.'
            : 'HeteroGraphSAGE used the indexed connections below for its experimental comparison. The main citation outlook uses the title-only model.')
        : 'This view maps the research connections available for this draft. A GraphSAGE comparison is unavailable for this review.');
    section.classList.add('ms-network');
    section.querySelector('h3').tabIndex = -1;
    if (!records.length) {
        section.append(msElement('p', 'No connected research was found for this manuscript.', 'ms-network-empty'));
        return {section, mount() {}};
    }

    const nodes = [{id: 'draft', title: report.title || report.filename, relations: []},
        ...records.map((record, index) => ({...record, id: `work-${index}`}))];
    const byId = new Map(nodes.map(node => [node.id, node]));
    const controls = msElement('div', null, 'ms-network-controls');
    const picker = msElement('label', 'Focus on a paper', 'ms-network-picker');
    const select = msElement('select');
    for (const node of nodes) select.add(new Option(node.id === 'draft' ? 'Uploaded manuscript' : node.title, node.id));
    picker.append(select);

    const canvas = msElement('div', null, 'ms-network-canvas');
    canvas.setAttribute('aria-hidden', 'true');
    const fallback = msElement('p', 'The graph could not load. You can still inspect each paper with the picker.', 'ms-network-empty');
    fallback.hidden = true;
    const inspector = msElement('article', null, 'ms-network-inspector');
    inspector.setAttribute('aria-live', 'polite');
    const legend = msElement('ul', null, 'ms-network-legend');
    legend.setAttribute('aria-label', 'Connection types');
    for (const kind of new Set(records.flatMap(record => record.relations))) {
        const {label, color, line} = manuscriptGraphRelations[kind];
        const item = msElement('li', label);
        item.style.setProperty('--relation-color', color);
        item.style.setProperty('--relation-line', line);
        legend.append(item);
    }

    let graph;
    function selectPaper(id, center = false) {
        const record = byId.get(id);
        const page = report.pages.find(item => item.number === record.page);
        const labels = record.relations.map(kind => manuscriptGraphRelations[kind].label);
        inspector.replaceChildren(
            msElement('p', [...labels, record.year].filter(Boolean).join(' · ') || 'Uploaded manuscript', 'ms-subtext'),
            msElement('h4', record.title),
        );
        if (record.graphInput) {
            inspector.append(msElement('p', 'Included in the GraphSAGE comparison.', 'ms-subtext'));
        }
        const links = msElement('div', null, 'ms-network-links');
        if (page) links.append(msButton(`See citation on ${page.label}`, () => openPage(page.number)));
        if (record.source) links.append(msButton('View source details', () => openSource(record.source)));
        if (record.url) links.append(msExternal('Open record', record.url));
        if (links.childElementCount) inspector.append(links);

        select.value = id;
        if (graph) {
            const node = graph.getElementById(id);
            graph.elements().removeClass('is-focused');
            if (id !== 'draft') node.connectedEdges().addClass('is-focused');
            node.addClass('is-selected');
            graph.nodes().not(node).removeClass('is-selected');
            const position = node.renderedPosition();
            if (center && (position.x < 0 || position.x > graph.width() || position.y < 0 || position.y > graph.height())) {
                graph.center(node);
            }
        }
    }
    select.addEventListener('change', () => selectPaper(select.value, true));
    selectPaper('draft');

    function zoomBy(factor) {
        if (graph) {
            graph.zoom({
                level: graph.zoom() * factor,
                renderedPosition: {x: graph.width() / 2, y: graph.height() / 2},
            });
        }
    }
    const zoom = msElement('div', null, 'ms-network-zoom');
    for (const [label, name, action] of [
        ['−', 'Zoom out', () => zoomBy(1 / 1.25)],
        ['+', 'Zoom in', () => zoomBy(1.25)],
        ['Fit', 'Fit graph to view', () => graph?.fit(26)],
    ]) {
        const button = msButton(label, action, 'ms-page-chip');
        button.setAttribute('aria-label', name);
        zoom.append(button);
    }
    controls.append(picker, zoom);
    section.append(controls, canvas, fallback, legend, inspector);

    function mount() {
        if (graph) {
            graph.resize();
            return;
        }
        if (typeof cytoscape !== 'function') {
            canvas.hidden = zoom.hidden = true;
            fallback.hidden = false;
            return;
        }
        const elements = nodes.flatMap(node => {
            const label = node.id === 'draft' ? 'Uploaded manuscript'
                : node.title.length > 39 ? `${node.title.slice(0, 36).trimEnd()}…` : node.title;
            const kind = node.relations[0] || 'draft';
            return [
                {data: {id: node.id, label}, classes: /^\S{17,}$/.test(label) ? `${kind} unbroken-label` : kind},
                ...node.relations.map(kind => ({
                    data: {id: `${node.id}-${kind}`, source: 'draft', target: node.id},
                    classes: kind,
                })),
            ];
        });
        graph = cytoscape({
            container: canvas,
            elements,
            autoungrabify: true,
            boxSelectionEnabled: false,
            minZoom: 0.04,
            maxZoom: 3.5,
            layout: {
                name: 'concentric', animate: false, padding: 28, minNodeSpacing: 37,
                concentric: node => node.id() === 'draft' ? 2 : 1,
                levelWidth: () => 1,
            },
            style: [
                {selector: 'node', style: {
                    'label': 'data(label)', 'shape': 'round-rectangle', 'width': 108, 'height': 43,
                    'color': '#203347', 'font-family': 'Inter, sans-serif', 'font-size': 11,
                    'text-valign': 'center', 'text-halign': 'center', 'text-wrap': 'wrap', 'text-max-width': 96,
                    'border-width': 1.4, 'border-color': '#abbfc3', 'background-color': '#eef3f2',
                }},
                {selector: 'node.draft', style: {
                    'width': 140, 'text-max-width': 126, 'height': 49, 'font-weight': 700, 'color': '#fff',
                    'background-color': '#22664e', 'border-color': '#22664e',
                }},
                {selector: 'node.unbroken-label', style: {'text-overflow-wrap': 'anywhere'}},
                {selector: 'edge', style: {'width': 1.8, 'curve-style': 'bezier', 'opacity': .66}},
                ...Object.entries(manuscriptGraphRelations).flatMap(([kind, theme]) => [
                    {selector: `node.${kind}`, style: {'background-color': theme.background, 'border-color': theme.color}},
                    {selector: `edge.${kind}`, style: {
                        'line-color': theme.color, 'line-style': theme.line, 'target-arrow-color': theme.color,
                        'target-arrow-shape': kind === 'reference' ? 'triangle' : 'none',
                    }},
                ]),
                {selector: 'node.is-selected', style: {'border-width': 4, 'border-color': '#123c31'}},
                {selector: 'edge.is-focused', style: {'width': 3, 'opacity': 1}},
            ],
        });
        canvas._cy = graph;
        graph.on('tap', 'node', event => selectPaper(event.target.id()));
        selectPaper(select.value);
    }
    return {section, mount};
}
