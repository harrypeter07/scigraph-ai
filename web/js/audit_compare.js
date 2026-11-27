// SciGraph 2.4 PRO - Audit, Verification Lab & Paper Comparison

        async function loadBenchmarks() {
            if (typeof loadForecastEvidence === 'function') return loadForecastEvidence();
        }

        async function loadVerifySummary() {
            try {
                await fetch('/api/v1/verify/summary');
            } catch (e) {}
        }

        let auditLiveChecked = false;
        async function loadAuditResults() {
            async function read(path) {
                const response = await fetch(path);
                if (!response.ok) throw new Error(`HTTP ${response.status}`);
                return response.json();
            }
            const [splits, archive, health] = await Promise.allSettled([
                read('/api/v1/meta/splits'), read('/api/v1/verify/audits'), read('/health')
            ]);
            for (const [id, label, key] of [
                ['auditTrainCount', 'Training', 'train_honest'],
                ['auditValCount', 'Validation', 'val'], ['auditTestCount', 'Held-out test', 'test']
            ]) {
                safeSetText(id, splits.status === 'fulfilled' ? `${label}: ${fmtNum(splits.value[key])}` : `${label} count unavailable`);
            }
            const report = archive.status === 'fulfilled' ? archive.value : null;
            const audit = report?.audits || {};
            safeSetText('auditEvidenceSource', report
                ? `Archived audit: ${report.timestamp_utc?.slice(0, 10) || 'date unavailable'}. Run the live check for the selected paper.`
                : 'Archived audit unavailable. You can still run the live check.');
            if (!auditLiveChecked) {
                const control = audit.future_poison_test;
                safeSetText('auditPoisonMeasure', control ? `Archived maximum change: ${control.max_diff}` : 'Unavailable');
                safeSetText('auditPoisonVerdict', control?.status || '—');
            }
            const shuffle = audit.label_shuffle_sanity;
            safeSetText('auditShuffleMeasure', shuffle ? `Shuffled validation macro-F1: ${shuffle.shuffled_val_macro_f1.toFixed(4)}` : 'Unavailable');
            safeSetText('auditShuffleVerdict', shuffle?.status || '—');
            const manifest = health.status === 'fulfilled' ? health.value.data_snapshot?.manifest_sha256 : null;
            safeSetText('auditManifestMeasure', manifest || 'Manifest checksum unavailable');
            safeSetText('auditManifestVerdict', manifest ? 'Checksum available' : '—');
        }



        let currentBlindId = null;
        async function runBlindTest() {
            const input = document.getElementById('blindInput');
            const inputVal = input.value.trim();
            const button = document.getElementById('blindRun');
            const status = document.getElementById('blindStatus');
            const card = document.getElementById('blindResultCard');
            const reveal = document.getElementById('revealBtn');
            if (button.disabled) return;
            status.classList.remove('is-error');
            if (!inputVal) {
                status.textContent = 'Enter an OpenAlex work ID.';
                input.focus();
                return;
            }
            currentBlindId = null;
            card.style.display = 'none';
            reveal.disabled = true;
            button.disabled = true;
            status.textContent = 'Generating forecast with the outcome hidden…';
            try {
                const res = await fetch(`/api/v1/verify/blind/${encodeURIComponent(inputVal)}`);
                const forecast = await res.json();
                if (!res.ok) {
                    throw new Error(typeof forecast.detail === 'string' ? forecast.detail : `Forecast unavailable (HTTP ${res.status}).`);
                }
                currentBlindId = String(forecast.paper_id || forecast.work_id || inputVal).split('/').pop();
                card.style.display = 'block';
                document.getElementById('blindTitle').textContent = forecast.title || 'Untitled';
                document.getElementById('blindMeta').textContent = `Published ${forecast.publication_year} · Cutoff ${forecast.cutoff_year} · ${forecast.split || 'Split unavailable'}`;
                
                document.getElementById('blindPredictedTier').textContent = forecast.predicted_impact_label || forecast.predicted_impact_class_label || '—';
                const probs = forecast.calibrated_probabilities || {};
                const topP = Math.max(...Object.values(probs).map(Number).filter(n => !Number.isNaN(n)), 0);
                document.getElementById('blindConfidence').textContent = topP ? `Prob: ${(topP * 100).toFixed(1)}%` : '—';

                // Reset Ground Truth Card
                document.getElementById('blindActualTier').textContent = '[Hidden]';
                document.getElementById('blindActualTier').style.color = 'var(--text-tertiary)';
                document.getElementById('blindActualDetails').textContent = 'Click Reveal Ground Truth to audit observed citations.';
                reveal.disabled = false;
                const enteredId = inputVal.split('/').pop();
                status.textContent = enteredId.toUpperCase() === currentBlindId.toUpperCase()
                    ? 'Forecast ready. Reveal the outcome when ready.'
                    : `Forecast ready. OpenAlex resolved the entry to ${currentBlindId}.`;
            } catch (err) {
                status.textContent = `Could not generate the forecast. ${err.message}`;
                status.classList.add('is-error');
            } finally {
                button.disabled = false;
            }
        }

        async function revealBlindTest() {
            const button = document.getElementById('revealBtn');
            const cleanId = currentBlindId;
            const details = document.getElementById('blindActualDetails');
            if (!cleanId || button.disabled) return;
            button.disabled = true;
            details.textContent = 'Retrieving the recorded outcome…';
            try {
                const res = await fetch(`/api/v1/verify/blind/${encodeURIComponent(cleanId)}/reveal`);
                const data = await res.json();
                if (currentBlindId !== cleanId) return;
                if (!res.ok) {
                    throw new Error(typeof data.detail === 'string' ? data.detail : `HTTP ${res.status}`);
                }
                const bt = data.backtest || data;
                document.getElementById('blindActualTier').textContent = bt.actual_label || data.actual_impact_class_label || '—';
                document.getElementById('blindActualTier').style.color = bt.is_correct_class ? 'var(--success-green)' : 'var(--warning-amber)';
                const actualC = bt.actual_future_citations_5y != null ? bt.actual_future_citations_5y : data.actual_future_citations_5y;
                const pct = bt.cohort_percentile != null ? bt.cohort_percentile : data.cohort_percentile;
                details.textContent = actualC == null
                    ? (bt.warning || 'The recorded citation outcome is unavailable for this paper.')
                    : `Actual citations in years 3–5: ${fmtNum(actualC)}${pct != null ? ` · ${Number(pct).toFixed(1)}th percentile` : ''}`;
            } catch (err) {
                if (currentBlindId === cleanId) {
                    details.textContent = `Could not reveal the outcome. ${err.message}`;
                    button.disabled = false;
                }
            }
        }

        // Spotcheck Handler
        async function runSpotcheck() {
            const button = document.getElementById('verifySpotcheckRun');
            const status = document.getElementById('verifySpotcheckStatus');
            if (button.disabled) return;
            button.disabled = true;
            status.classList.remove('is-error');
            status.textContent = 'Checking five sampled records against OpenAlex…';
            try {
                const res = await fetch('/api/v1/verify/spotcheck?n=5');
                const data = await res.json();
                if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : `HTTP ${res.status}`);
                const tbody = document.getElementById('spotcheckBody');
                const samples = data.sample_results || data.samples || [];
                const rows = samples.map(sample => {
                    const row = document.createElement('tr');
                    const match = sample.tier_match ?? sample.is_correct;
                    const values = [
                        String(sample.work_id || '').split('/').pop(), sample.title || sample.work_id,
                        sample.publication_year, sample.stored_window,
                        sample.live_window ?? sample.actual_future_citations_5y,
                        ['Low', 'Medium', 'High'][sample.stored_class], sample.live_label,
                        sample.live_window == null ? 'Unavailable' : match === true ? '✓ Match' : 'Mismatch'
                    ];
                    for (const value of values) row.insertCell().textContent = value ?? '—';
                    return row;
                });
                tbody.replaceChildren(...rows);
                status.textContent = samples.length
                    ? `${fmtNum(data.valid_count)} of ${samples.length} records verified against OpenAlex.`
                    : 'No records were returned.';
            } catch (err) {
                status.textContent = `Spot-check unavailable. ${err.message}`;
                status.classList.add('is-error');
            } finally {
                button.disabled = false;
            }
        }

        // Poison Test Handler
        async function runPoisonTest() {
            const inputVal = document.getElementById('auditPaperInput').value.trim() ||
                document.getElementById('paperInput').value.trim() || 'W2752782242';
            const button = document.getElementById('poisonRun');
            const card = document.getElementById('poisonResultCard');
            if (button.disabled) return;
            button.disabled = true;
            card.style.display = 'block';
            card.textContent = 'Adding simulated future citations and checking that the forecast stays the same…';

            try {
                const res = await fetch(`/api/v1/verify/poison/${encodeURIComponent(inputVal)}`);
                const data = await res.json();
                if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : `HTTP ${res.status}`);
                const passed = data.temporal_firewall_intact === true || data.invariance_holds === true;
                const delta = data.max_probability_delta ?? data.probability_delta;
                const result = document.createElement('strong');
                result.textContent = passed ? '✓ Forecast unchanged for this check' : '⚠ Forecast changed in this check';
                result.style.color = passed ? 'var(--success-green)' : 'var(--destructive-red)';
                const detail = document.createElement('p');
                detail.className = 'workspace-status';
                detail.textContent = [inputVal, `Added ${fmtNum(data.poison_citations_added)} citations in ${data.poison_injected_year}`, data.verdict, delta == null ? null : `Δ = ${Number(delta).toFixed(4)}`]
                    .filter(Boolean).join(' · ');
                card.replaceChildren(result, detail);
                auditLiveChecked = true;
                safeSetText('auditPoisonMeasure', delta == null ? 'Unavailable' : `Live maximum change: ${Number(delta).toFixed(4)}`);
                safeSetText('auditPoisonVerdict', passed ? 'Passed for this paper' : 'Changed in this check');
                if (data.positive_control) {
                    const positive = data.positive_control;
                    safeSetText('auditPositiveMeasure', `Added ${fmtNum(positive.citations_added)} cutoff-year citations. Maximum change: ${positive.max_probability_delta.toFixed(4)}.`);
                    safeSetText('auditPositiveVerdict', positive.passed ? 'Observed response' : 'No measurable response');
                }
            } catch (err) {
                card.textContent = `Could not run the invariance check. ${err.message}`;
            } finally {
                button.disabled = false;
            }
        }

        // Paper Comparison Handler
        async function comparePapers() {
            const idA = document.getElementById('compInputA').value.trim();
            const idB = document.getElementById('compInputB').value.trim();
            const button = document.getElementById('compareRun');
            const status = document.getElementById('compareStatus');
            const area = document.getElementById('compareResultsArea');
            if (button.disabled) return;
            status.classList.remove('is-error');
            if (!idA || !idB) {
                status.textContent = 'Enter a DOI or OpenAlex ID for both papers.';
                return;
            }
            button.disabled = true;
            area.style.display = 'none';
            status.textContent = 'Looking up both papers and calculating their forecasts…';

            async function getPaper(identifier, label) {
                if (!/^W\d+$/i.test(identifier) &&
                    !/openalex\.org\/W\d+/i.test(identifier) && !/10\.\d{4,9}\/\S+/.test(identifier)) {
                    throw new Error(`Could not compare paper ${label}. Enter an OpenAlex work ID or DOI.`);
                }
                const response = await fetch(`/api/v1/papers/predict/${encodeURIComponent(identifier)}`);
                const data = await response.json();
                if (!response.ok) {
                    throw new Error(`Could not compare paper ${label}. ${typeof data.detail === 'string' ? data.detail : `HTTP ${response.status}`}`);
                }
                return data;
            }
            try {
                const [dataA, dataB] = await Promise.all([getPaper(idA, 'A'), getPaper(idB, 'B')]);
                safeSetText('compHeaderA', dataA.title || 'Paper A');
                safeSetText('compHeaderB', dataB.title || 'Paper B');
                const tbody = document.getElementById('compareTableBody');
                const metrics = [
                    { name: 'Publication Year', a: dataA.publication_year, b: dataB.publication_year },
                    { name: 'Cutoff Boundary', a: dataA.cutoff_year, b: dataB.cutoff_year },
                    { name: 'Citations at Cutoff', a: fmtNum(cutoffCount(dataA)), b: fmtNum(cutoffCount(dataB)) },
                    { name: 'Predicted citations (years 3–5)', a: fmtNum(dataA.predicted_future_citations_5y), b: fmtNum(dataB.predicted_future_citations_5y) },
                    { name: 'Actual citations (years 3–5)', a: fmtNum((dataA.backtest || {}).actual_future_citations_5y), b: fmtNum((dataB.backtest || {}).actual_future_citations_5y) },
                    { name: 'Predicted Impact Tier', a: dataA.predicted_impact_label || dataA.predicted_label || '—', b: dataB.predicted_impact_label || dataB.predicted_label || '—' },
                    { name: 'Venue Quartile', a: dataA.venue?.quartile, b: dataB.venue?.quartile },
                    { name: 'Primary Field', a: dataA.primary_field, b: dataB.primary_field }
                ];
                const rows = metrics.map(metric => {
                    const row = document.createElement('tr');
                    const label = document.createElement('th');
                    label.scope = 'row';
                    label.textContent = metric.name;
                    row.append(label);
                    for (const value of [metric.a, metric.b]) {
                        const cell = row.insertCell();
                        cell.textContent = value ?? '—';
                    }
                    return row;
                });
                tbody.replaceChildren(...rows);
                area.style.display = 'block';
                status.textContent = 'Comparison ready.';
            } catch (err) {
                status.textContent = err.message;
                status.classList.add('is-error');
            } finally {
                button.disabled = false;
            }
        }
