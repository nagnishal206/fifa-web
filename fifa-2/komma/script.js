const navLinks = document.querySelectorAll('.nav-link');
const pageContentSections = document.querySelectorAll('.page-content');
const pageHeader = document.getElementById('page-header');
const refreshButton = document.getElementById('refresh-data-btn');

const API_BASE = '/api';

function switchPage(pageId) {
    navLinks.forEach(link => {
        link.classList.remove('active');
        if (link.getAttribute('data-page') === pageId) {
            link.classList.add('active');
            pageHeader.textContent = link.textContent;
        }
    });

    pageContentSections.forEach(section => {
        if (section.id === `${pageId}-page`) {
            section.classList.add('active-page');
            loadPageContent(pageId);
        } else {
            section.classList.remove('active-page');
        }
    });
}

navLinks.forEach(link => {
    link.addEventListener('click', () => {
        switchPage(link.getAttribute('data-page'));
    });
});

refreshButton.addEventListener('click', () => {
    alert('Refreshing data from server...');
    const currentPageId = document.querySelector('.nav-link.active').getAttribute('data-page');
    loadPageContent(currentPageId);
});

async function fetchData(endpoint, method = 'GET', body = null) {
    try {
        const options = {
            method,
            headers: {
                'Content-Type': 'application/json',
            }
        };
        if (body && method !== 'GET') {
            options.body = JSON.stringify(body);
        }
        
        const response = await fetch(API_BASE + endpoint, options);
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        return await response.json();
    } catch (error) {
        console.error('Error fetching data:', error);
        return null;
    }
}

async function loadPageContent(pageId) {
    const page = document.getElementById(`${pageId}-page`);
    page.innerHTML = '<div class="loading">⏳ Loading...</div>';
    
    switch (pageId) {
        case 'home':
            await loadHomePage(page);
            break;
        case 'predictions':
            await loadPredictionsPage(page);
            break;
        case 'simulator':
            await loadSimulatorPage(page);
            break;
        case 'analytics':
            await loadAnalyticsPage(page);
            break;
        case 'explorer':
            await loadExplorerPage(page);
            break;
    }
}

async function loadHomePage(page) {
    const overview = await fetchData('/overview');
    const data = await fetchData('/data');
    
    if (!overview || !data) {
        page.innerHTML = '<div class="error">Failed to load data</div>';
        return;
    }
    
    page.innerHTML = `
        <h3>📊 FIFA 2026 Overview</h3>
        <div class="card-grid">
            <div class="metric-card">
                <h3>${overview.qualified_teams}/48</h3>
                <p>Qualified Teams</p>
                <small>${overview.remaining_slots} remaining</small>
            </div>
            <div class="metric-card">
                <h3>${overview.total_teams}</h3>
                <p>Total Teams Tracked</p>
            </div>
            <div class="metric-card">
                <h3>${overview.historical_matches}</h3>
                <p>Historical Matches</p>
            </div>
            <div class="metric-card">
                <h3>${overview.model_accuracy}</h3>
                <p>Model Accuracy</p>
            </div>
        </div>
        
        <div class="metric-card">
            <h3>🏆 Qualified Teams</h3>
            <p>Currently qualified teams: ${data.qualified_teams.join(', ')}</p>
        </div>
    `;
}

async function loadPredictionsPage(page) {
    const teams = await fetchData('/teams');
    
    if (!teams) {
        page.innerHTML = '<div class="error">Failed to load teams</div>';
        return;
    }
    
    page.innerHTML = `
        <h3>🎯 Match Prediction</h3>
        <div class="metric-card">
            <div class="form-group">
                <label>🏠 Home Team:</label>
                <select id="home-team">
                    ${teams.teams.map(team => `<option value="${team}">${team}</option>`).join('')}
                </select>
            </div>
            <div class="form-group">
                <label>✈️ Away Team:</label>
                <select id="away-team">
                    ${teams.teams.map(team => `<option value="${team}">${team}</option>`).join('')}
                </select>
            </div>
            <button onclick="predictMatch()">Predict Match</button>
        </div>
        <div id="prediction-result"></div>
    `;
}

async function predictMatch() {
    const homeTeam = document.getElementById('home-team').value;
    const awayTeam = document.getElementById('away-team').value;
    const resultDiv = document.getElementById('prediction-result');
    
    if (homeTeam === awayTeam) {
        resultDiv.innerHTML = '<div class="error">Please select different teams</div>';
        return;
    }
    
    resultDiv.innerHTML = '<div class="loading">⏳ Predicting...</div>';
    
    const result = await fetchData('/predict', 'POST', { home_team: homeTeam, away_team: awayTeam });
    
    if (!result) {
        resultDiv.innerHTML = '<div class="error">Prediction failed</div>';
        return;
    }
    
    const pred = result.prediction;
    resultDiv.innerHTML = `
        <div class="metric-card">
            <h3>Prediction Result</h3>
            <p><strong>Predicted Outcome:</strong> ${pred.predicted_outcome}</p>
            <p><strong>Confidence:</strong> ${(pred.confidence * 100).toFixed(1)}%</p>
            <div class="card-grid">
                <div class="metric-card">
                    <h3>${(pred.prob_home_win * 100).toFixed(1)}%</h3>
                    <p>🏠 ${homeTeam} Win</p>
                </div>
                <div class="metric-card">
                    <h3>${(pred.prob_draw * 100).toFixed(1)}%</h3>
                    <p>⚖️ Draw</p>
                </div>
                <div class="metric-card">
                    <h3>${(pred.prob_away_win * 100).toFixed(1)}%</h3>
                    <p>✈️ ${awayTeam} Win</p>
                </div>
            </div>
        </div>
    `;
}

async function loadSimulatorPage(page) {
    page.innerHTML = `
        <h3>🏆 Tournament Simulator</h3>
        <div class="metric-card">
            <div class="form-group">
                <label>Number of Simulations:</label>
                <select id="n-simulations">
                    <option value="100">100 (Fast)</option>
                    <option value="500">500</option>
                    <option value="1000" selected>1000 (Recommended)</option>
                    <option value="5000">5000 (Slow)</option>
                </select>
            </div>
            <button onclick="runSimulation()">▶️ Run Simulation</button>
        </div>
        <div id="simulation-result"></div>
    `;
}

async function runSimulation() {
    const nSimulations = parseInt(document.getElementById('n-simulations').value);
    const resultDiv = document.getElementById('simulation-result');
    
    resultDiv.innerHTML = `<div class="loading">⏳ Running ${nSimulations} simulations...</div>`;
    
    const result = await fetchData('/simulate', 'POST', { n_simulations: nSimulations });
    
    if (!result) {
        resultDiv.innerHTML = '<div class="error">Simulation failed</div>';
        return;
    }
    
    const top20 = result.finalist_probabilities.slice(0, 20);
    
    resultDiv.innerHTML = `
        <div class="metric-card">
            <h3>🥇 Top 20 Finalist Probabilities</h3>
            <table>
                <thead>
                    <tr>
                        <th>Rank</th>
                        <th>Team</th>
                        <th>Probability</th>
                    </tr>
                </thead>
                <tbody>
                    ${top20.map((item, idx) => `
                        <tr>
                            <td>${idx + 1}</td>
                            <td>${item.team}</td>
                            <td>${(item.probability * 100).toFixed(2)}%</td>
                        </tr>
                    `).join('')}
                </tbody>
            </table>
        </div>
    `;
}

async function loadAnalyticsPage(page) {
    const rankings = await fetchData('/rankings?limit=50');
    
    if (!rankings) {
        page.innerHTML = '<div class="error">Failed to load rankings</div>';
        return;
    }
    
    page.innerHTML = `
        <h3>📊 FIFA World Rankings (Top 50)</h3>
        <div class="metric-card">
            <table>
                <thead>
                    <tr>
                        <th>Rank</th>
                        <th>Team</th>
                        <th>Points</th>
                        <th>Confederation</th>
                    </tr>
                </thead>
                <tbody>
                    ${rankings.rankings.map(team => `
                        <tr>
                            <td>${team.rank}</td>
                            <td>${team.team}</td>
                            <td>${team.points}</td>
                            <td>${team.confederation || 'N/A'}</td>
                        </tr>
                    `).join('')}
                </tbody>
            </table>
        </div>
    `;
}

async function loadExplorerPage(page) {
    const data = await fetchData('/data');
    
    if (!data) {
        page.innerHTML = '<div class="error">Failed to load data</div>';
        return;
    }
    
    page.innerHTML = `
        <h3>🔍 Data Explorer</h3>
        <div class="metric-card">
            <h4>System Information</h4>
            <p><strong>Total Teams:</strong> ${data.total_teams}</p>
            <p><strong>Qualified Teams:</strong> ${data.qualified_count}</p>
            <p><strong>Historical Matches:</strong> ${data.total_matches}</p>
        </div>
        <div class="metric-card">
            <h4>Data Sources</h4>
            <ul>
                <li>FIFA Rankings (Real Data)</li>
                <li>Historical Match Results</li>
                <li>Qualification Status</li>
            </ul>
        </div>
    `;
}

loadPageContent('home');
