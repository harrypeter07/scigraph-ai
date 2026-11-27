// SciGraph 2.4 PRO - Predictor View Logic

function peerTierLabel(label) {
    return String(label || '').replace(/High\s*(?:Impact|Tier)?\s*(?:\([^)]*\))?/gi, 'Top citation tier (sampled peers)')
        .replace(/Medium\s*(?:Impact|Tier)?\s*(?:\([^)]*\))?/gi, 'Middle citation tier (sampled peers)')
        .replace(/Low\s*(?:Impact|Tier)?\s*(?:\([^)]*\))?/gi, 'Lower citation tier (sampled peers)');
}

async function analyzeRandomReplay(button) {
    button.disabled = true;
    const status = document.getElementById('randomReplayStatus');
    if (status) status.textContent = 'Selecting a random held-out 2020 work…';
    try {
        const response = await fetch('/api/v1/papers/replay-sample', {cache:'no-store'});
        if (!response.ok) throw new Error('Eligible examples are unavailable on this server.');
        const sample = await response.json();
        document.getElementById('paperInput').value = sample.paper_id;
        await runPrediction();
        if (status) status.textContent = `Random selection: ${sample.paper_id}. Outcome hidden.`;
    } catch (error) {
        if (status) status.textContent = error.message;
    } finally { button.disabled = false; }
}

function renderHistoricalReplay(data) {
    const bt = data.backtest || {};
    const verified = bt.has_ground_truth === true && bt.actual_label != null && bt.actual_citations_window != null;
    const start = bt.window_start ?? Number(data.cutoff_year) + 1;
    const end = bt.window_end ?? Number(data.publication_year) + 5;
    safeSetText('replayTimeline', `Inputs: ${data.publication_year}–${data.cutoff_year} (publication year plus two calendar years). Outcome: ${start}–${end}. Later citation counts are excluded from forecast inputs.`);
    const membership = data.split === 'test' ? 'Held-out test record: not used to fit the selected classifier. This remains a retrospective development benchmark.' : data.split === 'train' ? 'Training record: this example cannot demonstrate unseen-paper performance.' : data.split === 'val' ? 'Validation record: used for selection or calibration, not an independent test.' : 'Outside the evaluated corpus: any observed outcome is a post-hoc OpenAlex check, not a held-out test.';
    safeSetText('replayMembership', membership);
    safeSetText('replayPrediction', peerTierLabel(data.predicted_label || data.predicted_impact_label || 'Unavailable'));
    const probs = data.calibrated_probabilities || {};
    safeSetText('replayProbabilities', Object.entries(probs).map(([tier, value]) => `${peerTierLabel(tier)}: ${(Number(value)*100).toFixed(1)}%`).join(' · '));
    safeSetText('replayModel', `Model: ${data.model_version || 'Unavailable'}`);
    const button = document.getElementById('revealOutcomeButton');
    const actual = document.getElementById('replayActual');
    if (actual) actual.hidden = true;
    if (button) {
        button.hidden = !verified;
        button.disabled = false;
        button.textContent = 'Reveal actual outcome';
        button.setAttribute('aria-expanded', 'false');
        button.onclick = () => {
            actual.hidden = false;
            button.setAttribute('aria-expanded', 'true');
            button.textContent = 'Outcome revealed';
            button.disabled = true;
            safeSetText('replayUnavailable', '');
            safeSetText('randomReplayStatus', 'Outcome revealed for this selection.');
        };
    }
    safeSetText('replayActualTier', verified ? peerTierLabel(bt.actual_label) : '');
    const thresholds = bt.threshold_provenance || {};
    const thresholdScope = {
        model_sample_field_year: 'model sample · same field and publication year',
        field_year: 'same field and publication year', field: 'field-level fallback · publication year differs',
        year: 'year-level fallback · field differs', global: 'global fallback', empirical_mean: 'mean threshold fallback'
    }[thresholds.cohort_level] || 'comparison group unavailable';
    safeSetText('replayThresholds', verified && Number.isFinite(thresholds.p50) && Number.isFinite(thresholds.p90)
        ? `Comparison group: ${data.primary_field || 'unknown field'} · ${data.publication_year} · ${thresholdScope}${thresholds.n ? ` · n=${thresholds.n.toLocaleString()}` : ''}. Outcome window ${start}–${end}: median ${thresholds.p50} citations; top-tier cutoff ${thresholds.p90}. Lower < ${thresholds.p50}; middle ${thresholds.p50}–<${thresholds.p90}; top ≥ ${thresholds.p90}. Ties share a tier.`
        : verified ? 'No usable comparison thresholds; the recorded citation count is shown without a peer-tier verdict.' : '');
    safeSetText('replayActualCount', verified ? `${fmtNum(bt.actual_citations_window)} recorded citations during ${start}–${end}. Window total, not lifetime citations.` : '');
    const onePaperCaveat = bt.verification_scope === 'external_openalex_posthoc'
        ? ' External post-hoc check, not part of test accuracy.'
        : ' A single paper is not a model accuracy estimate.';
    safeSetText('replayVerdict', verified ? `${bt.is_correct_class === true ? 'Matched: predicted and recorded citation tiers agree.' : bt.is_correct_class === false ? 'Did not match: predicted and recorded citation tiers differ.' : 'Match status unavailable.'}${onePaperCaveat}` : '');
    safeSetText('replaySource', verified ? `Source: ${bt.class_provenance || bt.provenance || 'Evaluation corpus'}${bt.openalex_updated_date ? ` · OpenAlex record updated ${bt.openalex_updated_date}` : ''}. Citation records may change.` : '');
    const source = document.getElementById('replaySourceLink');
    const cleanId = String(data.paper_id || '').split('/').pop();
    if (source) { source.hidden = !/^W\d+$/.test(cleanId); source.href = /^W\d+$/.test(cleanId) ? `https://openalex.org/${cleanId}` : '#'; }
    safeSetText('replayUnavailable', verified ? 'Outcome hidden until you choose to reveal it.' : `Actual outcome unavailable. ${bt.warning || 'No verified matching outcome exists in the evaluation corpus.'} No correctness verdict can be made.`);
    const download = document.getElementById('downloadReplayButton');
    if (download) download.onclick = () => {
        const record = {replay_type:'retrospective_backtest', paper_id:data.paper_id, title:data.title, input_years:[data.publication_year,data.cutoff_year], outcome_years:[start,end], split:data.split, model_version:data.model_version, prediction:data.predicted_label || data.predicted_impact_label, probabilities:probs, verification:bt, limitations:data.prediction_reliability, exported_at:new Date().toISOString()};
        const url = URL.createObjectURL(new Blob([JSON.stringify(record,null,2)], {type:'application/json'}));
        const a = document.createElement('a'); a.href = url; a.download = `scigraph-verification-${cleanId || 'paper'}.json`; a.click(); setTimeout(() => URL.revokeObjectURL(url),1000);
    };
}

function renderPaperFieldEvidence(data, evidence) {
    const host = document.getElementById('paperFieldFacts');
    if (!host) return;
    host.replaceChildren();
    const facts = data.model_insights?.input_facts || {};
    const thresholds = data.backtest?.threshold_provenance || {};
    const years = facts.citation_counts_by_year;
    const yearlyText = Array.isArray(years) && years.length
        ? years.map(item => `${item.year}: ${fmtNum(item.count)}`).join(' · ')
        : 'Annual history unavailable';
    const referenceScope = {
        field_year: 'same field + publication year',
        field_training_fallback: 'training history from this field; year not matched',
        global_training_fallback: 'global training reference; field not matched'
    }[facts.early_peer_reference_level] || 'reference cohort unavailable';
    const percentileText = Number.isFinite(facts.early_citation_peer_percentile)
        ? `${facts.early_citation_peer_percentile.toFixed(1)}th percentile · n=${Number(facts.early_peer_reference_n || 0).toLocaleString()} · ${referenceScope}`
        : 'Not measured';
    const thresholdScope = {
        model_sample_field_year: 'sampled field + publication year', field_year: 'field + publication year',
        field: 'field fallback', year: 'year fallback', global: 'global fallback', empirical_mean: 'mean fallback'
    }[thresholds.cohort_level] || 'unavailable';
    const thresholdSample = Number.isFinite(thresholds.n) ? ` · n=${Number(thresholds.n).toLocaleString()}` : '';
    const thresholdText = Number.isFinite(thresholds.p50) && Number.isFinite(thresholds.p90)
        ? `median ${fmtNum(thresholds.p50)} · top-tier cutoff ${fmtNum(thresholds.p90)} citations${thresholdSample} · ${thresholdScope}`
        : 'No cohort thresholds available';

    const fieldScores = evidence?.primary?.by_field || {};
    const fieldResult = fieldScores[data.primary_field];
    const perClass = fieldResult?.per_class || {};
    const fieldN = Object.entries(perClass).filter(([key]) => /^\d+$/.test(key)).reduce((sum, [, item]) => sum + Number(item.support || 0), 0);
    const fieldAccuracy = Number.isFinite(fieldResult?.accuracy)
        ? `${(fieldResult.accuracy * 100).toFixed(1)}% accuracy · n=${fieldN.toLocaleString()} · 2020 held-out field cohort`
        : 'No matching field-level test result';

    const values = [
        ['OpenAlex primary field', data.primary_field || 'Not assigned', `Topic: ${data.primary_topic || 'Not assigned'}`],
        ['Model input window', `${data.publication_year}–${data.cutoff_year}`, `Recorded early citations: ${yearlyText}`],
        ['Early citation standing', percentileText, facts.primary_field_in_training_vocabulary === false ? 'This field was not in the model training vocabulary.' : 'Used as a field-relative early-count input.'],
        ['Future citation peer cutoffs', thresholdText, `Outcome window: ${Number(data.publication_year) + 3}–${Number(data.publication_year) + 5}`],
        ['Historical accuracy in this field', fieldAccuracy, Number.isFinite(fieldResult?.macro_f1) ? `Macro-F1: ${(fieldResult.macro_f1 * 100).toFixed(1)}%` : 'Field was outside measured test fields.']
    ];
    for (const [labelText, valueText, detailText] of values) {
        const card = document.createElement('article'); card.className = 'paper-field-fact';
        const label = document.createElement('span'); label.className = 'paper-field-label'; label.textContent = labelText;
        const value = document.createElement('strong'); value.textContent = valueText;
        const detail = document.createElement('small'); detail.textContent = detailText;
        card.append(label, value, detail); host.appendChild(card);
    }
    safeSetText('paperFieldAccuracyNote', fieldResult
        ? 'Field accuracy is measured on sampled 2020 papers in this broad OpenAlex field. It is a historical group score, not the probability that this individual paper will succeed.'
        : 'No field-specific validation score is available for this paper’s field. The overall benchmark covers five broad fields and should not be assumed to transfer to an unmeasured field.');
}

function loadSample(id) {
    const input = document.getElementById('paperInput');
    if (input) input.value = id;
    const presetSel = document.getElementById('presetPaperSelect');
    if (presetSel) {
        for (let i = 0; i < presetSel.options.length; i++) {
            if (presetSel.options[i].value === id) {
                presetSel.selectedIndex = i;
                break;
            }
        }
    }
    runPrediction();
}

function onPresetSelect(id) {
    if (!id) return;
    const input = document.getElementById('paperInput');
    if (input) input.value = id;
    runPrediction();
}

async function runPrediction() {
    const inputEl = document.getElementById('paperInput');
    const inputVal = inputEl ? inputEl.value.trim() : '';
    const button = document.getElementById('btnRunPrediction');
    if (!inputVal || button.disabled) return;

    const empty = document.getElementById('predictionEmptyState');
    const area = document.getElementById('predictionResultsArea');
    const skeleton = document.getElementById('predictionSkeletonArea');
    const loader = document.getElementById('predictionLoadingArea');
    const loadTitle = document.getElementById('predictionLoadingTitle');
    const loadSub = document.getElementById('predictionLoadingSubtitle');
    const matches = document.getElementById('paperSearchMatches');
    const matchSelect = document.getElementById('paperSearchMatchSelect');
    const spinner = loader.querySelector('.sg-spinner');
    const isIdentifier = /^w\d+$/i.test(inputVal) ||
        /(?:^|\/)openalex\.org\/w\d+/i.test(inputVal) || /10\.\d{4,9}\/\S+/.test(inputVal);

    button.disabled = inputEl.disabled = true;
    matches.hidden = true;
    if (empty) empty.style.display = 'none';
    if (area) area.style.display = 'none';
    if (skeleton) skeleton.style.display = 'block';
    loader.style.display = 'block';
    spinner.hidden = false;
    loadTitle.textContent = isIdentifier ? 'Collecting citation history and preparing the forecast…' : 'Searching OpenAlex for matching titles…';
    loadSub.textContent = isIdentifier ? 'Checking citation coverage and the comparison group.' : '';

    try {
        const route = isIdentifier
            ? `/api/v1/papers/predict/${encodeURIComponent(inputVal)}?mode=${currentPredictionMode}`
            : `/api/v1/papers/search?q=${encodeURIComponent(inputVal)}`;
        const res = await fetch(route);
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
            throw new Error(typeof data.detail === 'string' ? data.detail : `Paper request failed (HTTP ${res.status}).`);
        }
        if (!isIdentifier) {
            if (!data.results?.length) throw new Error('No matching titles found. Try a DOI or OpenAlex ID.');
            matchSelect.replaceChildren(new Option('Select a paper', ''));
            for (const item of data.results) {
                matchSelect.add(new Option(`${item.title} (${item.publication_year || 'year unavailable'}) · ${item.id}`, item.id));
            }
            matches.hidden = false;
            loader.style.display = 'none';
            matchSelect.focus();
            return;
        }
        renderPrediction(data);
        loader.style.display = 'none';
        document.getElementById('paperFieldEvidencePanel')?.scrollIntoView({behavior:'smooth', block:'start'});
    } catch (err) {
        loader.style.display = 'block';
        spinner.hidden = true;
        loadTitle.textContent = 'Paper could not be loaded';
        loadSub.textContent = err.message;
    } finally {
        if (skeleton) skeleton.style.display = 'none';
        button.disabled = inputEl.disabled = false;
    }
}

function renderSplineWave(points, cutoffYear, pubYear) {
    const host = document.getElementById('predTrajectoryChart');
    if (!host) return;
    host.innerHTML = '';
    if (!points || !Array.isArray(points) || points.length === 0) {
        host.innerHTML = '<div style="font-size: 0.78rem; color: var(--text-secondary); padding: 1.5rem; text-align: center;">No yearly citation trajectory recorded for this work.</div>';
        return;
    }

    const sorted = [...points].sort((a, b) => a.year - b.year);
    const maxVal = Math.max(1, ...sorted.map(p => Number(p.cited_by_count || 0)));
    const W = 580;
    const H = 135;
    const padL = 35;
    const padR = 35;
    const padT = 24;
    const padB = 24;
    const innerW = W - padL - padR;
    const innerH = H - padT - padB;

    const coords = sorted.map((p, i) => {
        const x = padL + (sorted.length > 1 ? (i / (sorted.length - 1)) * innerW : innerW / 2);
        const y = padT + (1 - (Number(p.cited_by_count || 0) / maxVal)) * innerH;
        return { x, y, count: Number(p.cited_by_count || 0), year: Number(p.year) };
    });

    let curvePath = `M ${coords[0].x.toFixed(1)} ${coords[0].y.toFixed(1)}`;
    for (let i = 0; i < coords.length - 1; i++) {
        const p0 = coords[i === 0 ? 0 : i - 1];
        const p1 = coords[i];
        const p2 = coords[i + 1];
        const p3 = coords[i + 2 < coords.length ? i + 2 : i + 1];
        const cp1x = p1.x + (p2.x - p0.x) / 5.5;
        const cp1y = p1.y + (p2.y - p0.y) / 5.5;
        const cp2x = p2.x - (p3.x - p1.x) / 5.5;
        const cp2y = p2.y - (p3.y - p1.y) / 5.5;
        curvePath += ` C ${cp1x.toFixed(1)} ${cp1y.toFixed(1)}, ${cp2x.toFixed(1)} ${cp2y.toFixed(1)}, ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`;
    }

    const last = coords[coords.length - 1];
    const first = coords[0];
    const areaPath = `${curvePath} L ${last.x.toFixed(1)} ${(H - 12).toFixed(1)} L ${first.x.toFixed(1)} ${(H - 12).toFixed(1)} Z`;

    const svgNs = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(svgNs, 'svg');
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.setAttribute('preserveAspectRatio', 'none');
    svg.style.width = '100%';
    svg.style.height = '100%';

    svg.innerHTML = `
        <defs>
            <linearGradient id="splineAreaGrad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stop-color="#8B5CF6" stop-opacity="0.38"/>
                <stop offset="100%" stop-color="#8B5CF6" stop-opacity="0.0"/>
            </linearGradient>
            <filter id="neonSplineGlow" x="-20%" y="-20%" width="140%" height="140%">
                <feDropShadow dx="0" dy="0" stdDeviation="3.5" flood-color="#8B5CF6" flood-opacity="0.6"/>
            </filter>
        </defs>
        <line x1="${padL}" y1="${padT + innerH * 0.25}" x2="${W - padR}" y2="${padT + innerH * 0.25}" stroke="#1F293D" stroke-width="1" stroke-dasharray="3 3"/>
        <line x1="${padL}" y1="${padT + innerH * 0.65}" x2="${W - padR}" y2="${padT + innerH * 0.65}" stroke="#1F293D" stroke-width="1" stroke-dasharray="3 3"/>
        <line x1="${padL}" y1="${H - 12}" x2="${W - padR}" y2="${H - 12}" stroke="#1F293D" stroke-width="1"/>
        <path d="${areaPath}" fill="url(#splineAreaGrad)"/>
        <path d="${curvePath}" fill="none" stroke="#A78BFA" stroke-width="2.6" stroke-linecap="round" filter="url(#neonSplineGlow)"/>
    `;

    coords.forEach(pt => {
        const isCutoff = cutoffYear && pt.year === Number(cutoffYear);
        const circle = document.createElementNS(svgNs, 'circle');
        circle.setAttribute('cx', pt.x.toFixed(1));
        circle.setAttribute('cy', pt.y.toFixed(1));
        circle.setAttribute('r', isCutoff ? '5.5' : '4');
        circle.setAttribute('fill', isCutoff ? '#F59E0B' : '#10B981');
        circle.setAttribute('stroke', '#090D14');
        circle.setAttribute('stroke-width', '2');
        svg.appendChild(circle);

        const valText = document.createElementNS(svgNs, 'text');
        valText.setAttribute('x', pt.x.toFixed(1));
        valText.setAttribute('y', (pt.y - 8).toFixed(1));
        valText.setAttribute('text-anchor', 'middle');
        valText.setAttribute('fill', isCutoff ? '#FDE68A' : '#F8FAFC');
        valText.setAttribute('font-size', '10');
        valText.setAttribute('font-weight', '700');
        valText.setAttribute('font-family', 'var(--font-mono)');
        valText.textContent = pt.count > 9999 ? (pt.count / 1000).toFixed(1) + 'k' : String(pt.count);
        svg.appendChild(valText);

        const yrText = document.createElementNS(svgNs, 'text');
        yrText.setAttribute('x', pt.x.toFixed(1));
        yrText.setAttribute('y', String(H - 1));
        yrText.setAttribute('text-anchor', 'middle');
        yrText.setAttribute('fill', isCutoff ? '#F59E0B' : '#94A3B8');
        yrText.setAttribute('font-size', '9.5');
        yrText.setAttribute('font-weight', isCutoff ? '700' : '500');
        yrText.setAttribute('font-family', 'var(--font-mono)');
        yrText.textContent = isCutoff ? `${pt.year} ★` : String(pt.year);
        svg.appendChild(yrText);
    });

    host.appendChild(svg);
}

function renderPrediction(data) {
    window.scigraphCurrentPaperPrediction = data;
    renderPaperFieldEvidence(data, window.scigraphForecastEvidence || null);
    const empty = document.getElementById('predictionEmptyState');
    if (empty) empty.style.display = 'none';
    const skeleton = document.getElementById('predictionSkeletonArea');
    if (skeleton) skeleton.style.display = 'none';
    const area = document.getElementById('predictionResultsArea');
    if (area) area.style.display = 'block';

    // Populate Lead Metadata
    safeSetText('resPaperTitle', data.title || 'Untitled');
    safeSetText('resPubYear', data.publication_year || '—');
    safeSetText('resCutoffYear', data.cutoff_year || (data.publication_year ? (data.publication_year + 2) : '—'));
    safeSetText('resCutoffCits', fmtNum(cutoffCount(data)));
    safeSetText('resSplitStatus', data.split === 'test' ? 'Held-Out Test Sample' : data.split === 'val' ? 'Validation Sample' : data.split === 'train' ? 'Training Sample' : 'Outside Benchmark');

    // OpenAlex Link
    const cleanId = (data.paper_id || '').split('/').pop();
    const linkEl = document.getElementById('resOpenAlexLink');
    if (linkEl && cleanId) {
        linkEl.href = `https://openalex.org/${cleanId}`;
        linkEl.textContent = `OpenAlex Verified Record (${cleanId}) ↗`;
    }

    // Authors Line
    const authorsList = data.authors && data.authors.length > 0 ? data.authors.join(', ') : 'Authors cataloged in OpenAlex';
    safeSetText('resAuthorsLine', authorsList);

    // Venue Line & Prestige
    let venueText = 'Peer-Reviewed Literature';
    let venuePrestige = 'Standard Peer-Reviewed';
    const v = data.venue || {};
    if (v && v.venue_name) {
        const quartile = v.quartile || v.core_rank || 'Peer-Reviewed';
        venueText = `Published in <strong>${v.venue_name}</strong> (${quartile})`;
        venuePrestige = `${v.venue_name.slice(0, 36)} (${quartile})`;
    }
    safeSetHtml('resVenueLine', venueText);
    safeSetText('econVenuePrestige', venuePrestige);

    // Scientometrics & Access Economics Strip
    const econ = data.access_economics || {};
    if (econ.is_oa) {
        safeSetHtml('econModelVal', `<span style="color: var(--success-green); font-weight: 700;">Open Access (${(econ.oa_status || 'OA').toUpperCase()})</span>`);
        if (econ.apc_paid_usd != null && econ.apc_paid_usd > 0) {
            safeSetText('econApcVal', `$${Math.round(econ.apc_paid_usd).toLocaleString()} USD (Author Paid)`);
        } else if (econ.apc_list_usd != null && econ.apc_list_usd > 0) {
            safeSetText('econApcVal', `$${Math.round(econ.apc_list_usd).toLocaleString()} USD (List Price)`);
        } else {
            safeSetText('econApcVal', `Institutional / Diamond OA (No APC required)`);
        }

        const advPct = econ.empirical_cohort_oa_advantage_pct;
        const advCol = document.getElementById('econAdvCol');
        if (advCol) {
            if (advPct != null && advPct > 0) {
                advCol.style.display = 'block';
                safeSetText('econAdvVal', `+${advPct.toFixed(1)}% citation volume`);
            } else {
                advCol.style.display = 'none';
            }
        }
    } else {
        safeSetHtml('econModelVal', `<span style="color: var(--text-ink); font-weight: 600;">Traditional Subscription (Paywalled)</span>`);
        safeSetText('econApcVal', `Subscription Access (No author APC required)`);
        const advCol = document.getElementById('econAdvCol');
        if (advCol) advCol.style.display = 'none';
    }

    // CD Disruption Index & Lineage
    const lineage = data.lineage || {};
    if (lineage.cd_disruption_index != null) {
        const cd = Number(lineage.cd_disruption_index);
        const cdDesc = cd < -0.01 ? 'Consolidating milestone' : (cd > 0.01 ? 'Disruptive innovation' : 'Neutral lineage');
        safeSetText('econDisruptionVal', `${cd.toFixed(3)} (${cdDesc})`);
    } else {
        safeSetText('econDisruptionVal', `Cataloged Lineage`);
    }

    // Column 1: Model Prediction & Calibrated Probabilities
    const badgeEl = document.getElementById('resImpactBadge');
    const predCls = data.predicted_impact_class;
    if (badgeEl) {
        badgeEl.className = 'dash-kpi-badge ' + (predCls === 2 ? 'positive' : (predCls === 1 ? 'purple' : 'dim'));
        if (predCls === 2) {
            badgeEl.textContent = 'Top citation tier · sampled peers';
        } else if (predCls === 1) {
            badgeEl.textContent = 'Middle citation tier · sampled peers';
        } else {
            badgeEl.textContent = 'Lower citation tier · sampled peers';
        }
    }

    const probs = data.calibrated_probabilities || data.class_probabilities || {};
    const pickProb = (keys) => {
        for (const k of keys) {
            if (probs[k] != null) return (Number(probs[k]) * 100).toFixed(1);
        }
        return null;
    };
    const pHigh = pickProb(['High (>=90th)', 'High']);
    const pMed = pickProb(['Medium (50-90th)', 'Medium']);
    const pLow = pickProb(['Low (<50th)', 'Low']);

    safeSetText('probHighVal', pHigh != null ? `${pHigh}%` : '—');
    const bHigh = document.getElementById('probHighBar');
    if (bHigh) bHigh.style.width = pHigh != null ? `${pHigh}%` : '0%';

    safeSetText('probMedVal', pMed != null ? `${pMed}%` : '—');
    const bMed = document.getElementById('probMedBar');
    if (bMed) bMed.style.width = pMed != null ? `${pMed}%` : '0%';

    safeSetText('probLowVal', pLow != null ? `${pLow}%` : '—');
    const bLow = document.getElementById('probLowBar');
    if (bLow) bLow.style.width = pLow != null ? `${pLow}%` : '0%';

    const predWindow = data.predicted_future_citations_5y != null ? data.predicted_future_citations_5y : data.citations_in_window;
    safeSetText('resPredWindowCits', fmtNum(predWindow));

    renderHistoricalReplay(data);

    // Glowing continuous spline wave curve
    renderSplineWave((data.trajectory || []).filter(point => Number(point.year) <= Number(data.cutoff_year)), data.cutoff_year, data.publication_year);

    // Update Provenance Pill for Mode M vs Mode G
    const provPill = document.getElementById('forecastProvenancePill');
    if (provPill) {
        if (data.mode === 'G' || data.gemini_reasoning) {
            provPill.textContent = `${data.model_version || 'Statistical model'} + AI commentary`;
            provPill.style.background = '#DBEAFE';
            provPill.style.color = '#1D4ED8';
        } else {
            provPill.textContent = data.model_version || 'Statistical model';
            provPill.style.background = '';
            provPill.style.color = '';
        }
    }

    // Update Gemini Reasoning Card
    const geminiCard = document.getElementById('geminiReasoningCard');
    const geminiText = document.getElementById('geminiReasoningText');
    const geminiConf = document.getElementById('geminiConfidenceScore');
    if (geminiCard && geminiText) {
        if (data.gemini_reasoning) {
            geminiCard.style.display = 'block';
            geminiText.textContent = `AI-generated commentary; verify source claims. ${data.gemini_reasoning}`;
            if (geminiConf && data.confidence) {
                geminiConf.textContent = `Confidence: ${(data.confidence * 100).toFixed(0)}%`;
            }
        } else {
            geminiCard.style.display = 'none';
        }
    }

    // Render Executive Dark Dashboard Widgets
    renderDashboardWidgets(data);

    // Render Subgraph
    renderSubgraph(data);
}

function renderDashboardWidgets(data) {
    if (!data) return;

    const cutoffCits = Number(cutoffCount(data) || 0);
    const pubY = data.publication_year || 2024;
    const cY = data.cutoff_year || (pubY + 2);
    const yearsSpan = Math.max(1, cY - pubY + 1);
    const velocity = (cutoffCits / yearsSpan).toFixed(1);

    // 1. Top KPI: Cutoff Ingested Citations
    safeSetText('kpiCutoffCitsVal', fmtNum(cutoffCits));
    const trendBadge = document.getElementById('kpiCutoffTrend');
    if (trendBadge) {
        trendBadge.textContent = `${velocity} citations/calendar year on average`;
    }

    // 2. Top KPI: SCImago & DOAJ Access
    const v = data.venue || {};
    const quartile = v.quartile || v.core_rank;
    safeSetText('kpiVenueQuartile', quartile ? `${quartile} (catalog)` : 'Rank unavailable');
    const econ = data.access_economics || {};
    const doajBadge = document.getElementById('kpiDoajBadge');
    if (doajBadge) {
        doajBadge.textContent = econ.is_oa ? `${(econ.oa_status || 'OA').toUpperCase()} OA` : 'Subscription';
        doajBadge.className = 'dash-kpi-badge ' + (econ.is_oa ? 'positive' : 'dim');
    }

    // 3. Segmented Level Comparison Gauges (Cutoff vs P90)
    const bt = data.backtest || {};
    const tProv = bt.threshold_provenance || {};
    const p90 = typeof tProv.p90 === 'number' ? Math.round(tProv.p90) : null;
    safeSetText('gaugeValCutoff', fmtNum(cutoffCits));
    safeSetText('gaugeValP90', fmtNum(p90));

    const cutoffRatio = Number(data.model_insights?.early_citation_percentile || 0) / 100;
    const litCount = Math.min(5, Math.max(0, Math.round(cutoffRatio * 5)));
    const cutoffBarsEl = document.getElementById('gaugeBarsCutoff');
    if (cutoffBarsEl) {
        cutoffBarsEl.innerHTML = '';
        for (let i = 0; i < 5; i++) {
            const bar = document.createElement('div');
            bar.className = 'segmented-bar-pill ' + (i < litCount ? 'green-lit' : 'dim');
            cutoffBarsEl.appendChild(bar);
        }
    }

    // 4. Observed annual counts; no synthetic cohort-density heatmap.
    const heatGrid = document.getElementById('citationHeatmapGrid');
    const annual = data.model_insights?.annual_citations;
    if (heatGrid) {
        heatGrid.innerHTML = '';
        heatGrid.style.gridTemplateColumns = 'repeat(3, 1fr)';
        if (Array.isArray(annual) && annual.length === 3) {
            annual.forEach((count, index) => {
                const cell = document.createElement('div');
                cell.className = 'heatmap-cell lvl-' + Math.round(4*count/Math.max(1, ...annual));
                cell.style.height = '52px';
                cell.textContent = `${pubY+index}: ${fmtNum(count)}`;
                cell.title = `Observed citations in ${pubY+index}: ${count}`;
                heatGrid.appendChild(cell);
            });
        } else {
            heatGrid.textContent = 'Annual citation history unavailable';
        }
    }
    ['heatStatPre', 'heatStatHorizon', 'heatStatOutlier'].forEach((id, index) => safeSetText(id, annual ? fmtNum(annual[index]) : '—'));
    safeSetText('citationHeatmapNote', annual ? `Observed acceleration: ${annual[2]-2*annual[1]+annual[0]} citations per calendar-year step. This describes recorded counts, not future adoption.` : 'No measured annual profile is available.');

    // 5. Calibrated Probabilities Donut Chart
    const probs = data.calibrated_probabilities || data.class_probabilities || {};
    const pickP = (keys) => {
        for (const k of keys) {
            if (probs[k] != null) return Number(probs[k]) * 100;
        }
        return 0;
    };
    const pHigh = pickP(['High (>=90th)', 'High']);
    const pMed = pickP(['Medium (50-90th)', 'Medium']);
    const pLow = pickP(['Low (<50th)', 'Low']);
    const maxP = Math.max(pHigh, pMed, pLow);
    const topTier = maxP === pHigh ? 'Top peer tier' : (maxP === pMed ? 'Middle peer tier' : 'Lower peer tier');
    const predCls = data.predicted_impact_class;

    safeSetText('donutCenterPct', `${maxP.toFixed(1)}%`);
    safeSetText('donutCenterTier', topTier);

    const cHigh = document.getElementById('donutCircleHigh');
    const cMed = document.getElementById('donutCircleMed');
    const cLow = document.getElementById('donutCircleLow');

    if (cHigh && cMed && cLow) {
        const highArc = Math.max(0.1, pHigh).toFixed(1);
        cHigh.setAttribute('stroke-dasharray', `${highArc} ${(100 - highArc).toFixed(1)}`);
        cHigh.setAttribute('stroke-dashoffset', '0');

        const medArc = Math.max(0.1, pMed).toFixed(1);
        cMed.setAttribute('stroke-dasharray', `${medArc} ${(100 - medArc).toFixed(1)}`);
        cMed.setAttribute('stroke-dashoffset', `-${highArc}`);

        const lowArc = Math.max(0.1, pLow).toFixed(1);
        const lowOffset = (pHigh + pMed).toFixed(1);
        cLow.setAttribute('stroke-dasharray', `${lowArc} ${(100 - lowArc).toFixed(1)}`);
        cLow.setAttribute('stroke-dashoffset', `-${lowOffset}`);
    }

    // 6. Vibrant Illuminated Decision Card
    const hlEl = document.getElementById('luminousInsightHeadline');
    const bdEl = document.getElementById('luminousInsightBody');
    if (hlEl) {
        hlEl.textContent = `${topTier}: estimated probability ${maxP.toFixed(1)}%.`;
    }
    if (bdEl) {
        const titleSnippet = data.title ? `"${data.title.slice(0, 42)}..."` : 'This paper';
        const vName = v.venue_name || 'peer-reviewed venue';
        const evidence = data.model_evidence || {};
        bdEl.textContent = `${titleSnippet} has ${fmtNum(cutoffCits)} recorded early citations. Model: ${data.model_version || 'unavailable'}. ${evidence.gnn_used_for_tier ? 'Graph context contributes to this forecast; inspect the measured model sensitivity.' : 'The tier comes from paper features. The relationship graph provides descriptive context; predictive graph benefit has not been established.'} Citation impact does not measure scientific validity.`;
        if (data.graph_evidence && evidence.gnn_used_for_tier) {
            const delta = Number(data.graph_evidence.predicted_class_delta_percentage_points);
            bdEl.textContent += ` Removing citation messages changes the predicted-tier probability by ${Math.abs(delta).toFixed(2)} percentage points (${delta >= 0 ? 'messages support this tier' : 'messages oppose this tier'}). This is model sensitivity, not causation.`;
        }
        const experimental = data.graph_evidence?.uncalibrated_experimental_gnn_probabilities;
        if (experimental && !evidence.gnn_used_for_tier) {
            bdEl.textContent += ` Experimental GNN output (uncalibrated): Low ${(experimental[0]*100).toFixed(1)}%, Medium ${(experimental[1]*100).toFixed(1)}%, High ${(experimental[2]*100).toFixed(1)}%. Validation retained the tabular forecast.`;
            const graphDelta = Number(data.graph_evidence.experimental_gnn_message_delta_percentage_points);
            bdEl.textContent += ` Removing messages changes the GNN's own predicted-tier probability by ${Math.abs(graphDelta).toFixed(2)} percentage points. This describes the experimental GNN, not the selected forecast.`;
        }
        if (data.prediction_reliability?.reasons?.length) {
            bdEl.textContent += ` Evidence limitations: ${data.prediction_reliability.reasons.join(', ').replaceAll('_', ' ')}.`;
        }
    }

    // 7. Empirical Velocity Speedometer Radial Arc
    const observedPercentile = data.model_insights?.early_citation_percentile;
    const cohortPct = observedPercentile == null ? null : Math.round(Number(observedPercentile));
    safeSetText('speedometerVal', cohortPct == null ? 'Unavailable' : `${cohortPct}% early citations`);
    const speedoFill = document.getElementById('speedoArcFill');
    if (speedoFill) {
        const totalArc = 251.2;
        const offset = totalArc * (1 - cohortPct / 100);
        speedoFill.style.strokeDashoffset = String(Math.max(0, Math.min(totalArc, offset)));
    }
}

function toggleGraphSection() {
    const panel = document.getElementById('graphCollapsiblePanel');
    const icon = document.getElementById('graphToggleIcon');
    if (!panel) return;
    const isOpen = panel.classList.contains('open');
    if (isOpen) {
        panel.classList.remove('open');
        if (icon) icon.textContent = '▾ View Graph & Node Attribution';
    } else {
        panel.classList.add('open');
        if (icon) icon.textContent = '▴ Hide Graph & Node Attribution';
        if (typeof cy !== 'undefined' && cy) {
            setTimeout(() => {
                cy.resize();
                cy.fit(30);
            }, 120);
        }
    }
}


