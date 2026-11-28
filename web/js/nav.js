// SciGraph 2.4 PRO - Navigation & Mode Synchronization

let currentTopicMode = 'M';
let currentPredictionMode = 'M';

        function switchTab(viewId) {
            const targetView = document.getElementById(viewId);
            if (!targetView) return;
            const changed = !targetView.classList.contains('active');
            const fromDrawer = document.body.classList.contains('mobile-nav-open');
            document.querySelectorAll('.view-pane').forEach(el => el.classList.remove('active'));
            document.querySelectorAll('.nav-link').forEach(el => {
                el.classList.remove('active');
                el.removeAttribute('aria-current');
            });

            targetView.classList.add('active');

            const idMap = {
                'viewManuscript': { link: 'tabLinkManuscript', title: 'Manuscript Review' },
                'viewTeacherVerify': { link: 'tabLinkTeacherVerify', title: 'Held-Out Verification' },
                'viewPredictor': { link: 'tabLinkPredictor', title: 'Published Paper Forecast' },
                'viewTopicFeasibility': { link: 'tabLinkTopicFeasibility', title: 'Topic Feasibility' },
                'viewVerifyLab': { link: 'tabLinkVerify', title: 'Verification Lab' },
                'viewAudit': { link: 'tabLinkAudit', title: 'Temporal & Leakage Audit' },
                'viewBenchmarks': { link: 'tabLinkBenchmarks', title: 'Accuracy & Evidence' },
                'viewCompare': { link: 'tabLinkCompare', title: 'Paper Comparison' },
                'viewSettings': { link: 'tabLinkSettings', title: 'Settings' }
            };

            if (idMap[viewId]) {
                const navLink = document.getElementById(idMap[viewId].link);
                if (navLink) {
                    navLink.classList.add('active');
                    navLink.setAttribute('aria-current', 'page');
                }
                const breadcrumb = document.getElementById('activeBreadcrumb');
                safeSetText(breadcrumb, idMap[viewId].title);
                breadcrumb.title = idMap[viewId].title;
            }

            // Sync Topbar Center Pills
            document.querySelectorAll('.topbar-pill-btn').forEach(p => p.classList.remove('active'));
            const pillMap = {
                'viewPredictor': 'pillPredictor',
                'viewTeacherVerify': 'pillTeacher',
                'viewAudit': 'pillAudit',
                'viewTopicFeasibility': 'pillTopic'
            };
            if (pillMap[viewId]) {
                const pEl = document.getElementById(pillMap[viewId]);
                if (pEl) pEl.classList.add('active');
            }

            // Close mobile menu drawer on selection
            closeMobileMenu();
            if (changed) window.scrollTo({top: 0});
            if (fromDrawer) {
                const heading = targetView.querySelector('h1') || targetView;
                heading.tabIndex = -1;
                heading.focus({preventScroll: true});
            }

            // Lazy load data for tabs when selected
            if (viewId === 'viewTeacherVerify') {
                if (typeof teacherCorpusSamples !== 'undefined' && teacherCorpusSamples.length === 0) loadTeacherCorpus();
                loadTeacherScoreboardAndFooter();
            }
            if (viewId === 'viewTopicFeasibility') {
                loadTopicPresets();
            }
            if (viewId === 'viewVerifyLab') loadVerifySummary();
            if (viewId === 'viewAudit') loadAuditResults();
            if (viewId === 'viewBenchmarks') loadBenchmarks();
            if (viewId === 'viewPredictor' && typeof cy !== 'undefined' && cy) requestAnimationFrame(() => cy?.resize());
        }


        function setTopicMode(mode) {
            currentTopicMode = mode;
            const btnM = document.getElementById('topicModeBtnM');
            const btnG = document.getElementById('topicModeBtnG');
            if (btnM) btnM.classList.toggle('active', mode === 'M');
            if (btnG) btnG.classList.toggle('active', mode === 'G');

            // Sync with global mode toggle
            if (typeof setPredictionMode === 'function') {
                const topM = document.getElementById('topbarModeBtnM');
                const topG = document.getElementById('topbarModeBtnG');
                if (topM && topG) {
                    topM.classList.toggle('active', mode === 'M');
                    topG.classList.toggle('active', mode === 'G');
                }
            }

            // Update pill if results are visible
            const pill = document.getElementById('topicAnalysisModePill');
            if (pill) {
                pill.textContent = mode === 'G' ? 'Mode G (Gemini Intelligence)' : 'Mode M (Scientometrics)';
                pill.style.background = mode === 'G' ? '#DBEAFE' : '#E5E7EB';
                pill.style.color = mode === 'G' ? '#1E40AF' : '#374151';
            }
        }


        function setPredictionMode(mode) {
            currentPredictionMode = (mode || 'M').toUpperCase();
            const isM = (currentPredictionMode === 'M');
            
            // Global Synchronization: Sync ALL mode buttons and variables
            currentTopicMode = currentPredictionMode;
            const syncBtn = (idM, idG) => {
                const bM = document.getElementById(idM);
                const bG = document.getElementById(idG);
                if (bM) {
                    bM.classList.toggle('active', isM);
                    bM.setAttribute('aria-pressed', String(isM));
                }
                if (bG) {
                    bG.classList.toggle('active', !isM);
                    bG.setAttribute('aria-pressed', String(!isM));
                }
            };
            syncBtn('topbarModeBtnM', 'topbarModeBtnG');
            syncBtn('predModeBtnM', 'predModeBtnG');
            syncBtn('teacherModeBtnM', 'teacherModeBtnG');
            syncBtn('topicModeBtnM', 'topicModeBtnG');
            
            const topicPill = document.getElementById('topicActiveEnginePill');
            if (topicPill) {
                topicPill.textContent = isM ? 'Mode M (Scientometrics)' : 'Mode G (Gemini Intelligence)';
                topicPill.style.background = isM ? '#F1F5F9' : '#DBEAFE';
                topicPill.style.color = isM ? '#475569' : '#1E40AF';
            }

            // If a prediction or teacher view is currently displayed, re-run with selected mode
            const activeView = document.querySelector('.view-pane.active');
            if (activeView && activeView.id === 'viewPredictor') {
                const resultsArea = document.getElementById('predictionResultsArea');
                if (resultsArea && resultsArea.style.display !== 'none') {
                    runPrediction();
                }
            } else if (activeView && activeView.id === 'viewTeacherVerify') {
                const teachRes = document.getElementById('teacherFreezeResult');
                if (teachRes && teachRes.style.display !== 'none') {
                    teacherPredictAndCompare();
                }
            }
        }

        const mobileWorkspace = window.matchMedia('(max-width: 900px)');
        function setMobileMenu(isOpen, restoreFocus = false) {
            const sidebar = document.getElementById('workspaceSidebar');
            const overlay = document.getElementById('mobileNavOverlay');
            const toggle = document.getElementById('mobileMenuBtn');
            const main = document.querySelector('.app-main');
            const open = mobileWorkspace.matches && isOpen;
            const wasOpen = document.body.classList.contains('mobile-nav-open');
            sidebar.classList.toggle('open', open);
            sidebar.inert = mobileWorkspace.matches && !open;
            main.inert = open;
            overlay.classList.toggle('open', open);
            document.body.classList.toggle('mobile-nav-open', open);
            toggle.setAttribute('aria-expanded', String(open));
            if (open) document.getElementById('mobileNavClose').focus();
            else if (wasOpen && restoreFocus && mobileWorkspace.matches) toggle.focus();
        }

        function toggleMobileMenu() {
            setMobileMenu(!document.body.classList.contains('mobile-nav-open'), true);
        }

        function closeMobileMenu(restoreFocus = false) {
            setMobileMenu(false, restoreFocus);
        }

        mobileWorkspace.addEventListener('change', () => closeMobileMenu());
        document.addEventListener('DOMContentLoaded', () => closeMobileMenu());
        document.addEventListener('keydown', event => {
            if (event.key === 'Escape' && document.body.classList.contains('mobile-nav-open')) closeMobileMenu(true);
        });

