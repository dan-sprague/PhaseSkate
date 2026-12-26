```@raw html
---
layout: page
---
```

````@raw html
<div class="pdb-page">

<h1 class="pdb-title">posteriordb comparison</h1>
<p class="pdb-subtitle">Posterior means and standard deviations next to the reference posteriors (long Stan runs) from <a href="https://github.com/stan-dev/posteriordb" target="_blank">posteriordb</a>. The draws were made in March 2026 with an earlier version of the sampler and an earlier way of writing the models; the models shown here have the same log density and gradient to rounding error. Differences include Monte Carlo error on both sides. The models are mostly small regressions, so this says little about large or unusual ones.</p>

<div class="pdb-stats">
  <div class="pdb-stat"><div class="pdb-stat-value">41</div><div class="pdb-stat-label">Models</div></div>
  <div class="pdb-stat"><div class="pdb-stat-value">274</div><div class="pdb-stat-label">Parameters</div></div>
</div>

<div class="pdb-scatter-card">
  <div id="pdb-scatter-means" style="height:480px;"></div>
</div>

<table class="pdb-table">
  <thead>
    <tr><th>Posterior</th><th>Category</th><th>Dim</th><th>Params</th><th>Time</th><th>Max Rel Err</th><th></th></tr>
  </thead>
  <tbody>
    <tr>
      <td class="pdb-name">eight_schools-eight_schools_noncentered</td>
      <td><span class="pdb-cat" style="background:rgba(63,185,80,0.15);color:#3fb950">Hierarchical</span></td>
      <td>10</td><td>10</td><td>9.3s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0351</span></td>
      <td><button class="pdb-inspect-btn" data-target="eight_schools-eight_schools_noncentered">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-eight_schools-eight_schools_noncentered" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>mu</td><td>4.513</td><td>4.4105</td><td>3.257</td><td>3.309</td><td>0.0232</td></tr>
          <tr><td>tau</td><td>3.5271</td><td>3.6021</td><td>3.129</td><td>3.198</td><td>0.0208</td></tr>
          <tr><td>theta[1]</td><td>6.303</td><td>6.1505</td><td>5.648</td><td>5.616</td><td>0.0248</td></tr>
          <tr><td>theta[2]</td><td>4.9923</td><td>4.9396</td><td>4.577</td><td>4.646</td><td>0.0107</td></tr>
          <tr><td>theta[3]</td><td>3.9228</td><td>3.9059</td><td>5.242</td><td>5.281</td><td>0.0032</td></tr>
          <tr><td>theta[4]</td><td>4.9114</td><td>4.796</td><td>4.66</td><td>4.771</td><td>0.0241</td></tr>
          <tr><td>theta[5]</td><td>3.7766</td><td>3.6144</td><td>4.622</td><td>4.615</td><td>0.0351</td></tr>
          <tr><td>theta[6]</td><td>4.0405</td><td>4.0511</td><td>4.764</td><td>4.796</td><td>0.0022</td></tr>
          <tr><td>theta[7]</td><td>6.2777</td><td>6.3172</td><td>5.017</td><td>5.003</td><td>0.0062</td></tr>
          <tr><td>theta[8]</td><td>5.0101</td><td>4.884</td><td>5.241</td><td>5.318</td><td>0.0237</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-eight_schools-eight_schools_noncentered" style="height:350px;"></div></div>
        <div id="code-eight_schools-eight_schools_noncentered"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">sblrc-blr</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>6</td><td>6</td><td>1.6s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.003</span></td>
      <td><button class="pdb-inspect-btn" data-target="sblrc-blr">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-sblrc-blr" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>0.99967</td><td>0.99965</td><td>0.0009806</td><td>0.0009826</td><td>0.0</td></tr>
          <tr><td>beta[2]</td><td>0.99874</td><td>0.99873</td><td>0.00101</td><td>0.001006</td><td>0.0</td></tr>
          <tr><td>beta[3]</td><td>0.9982</td><td>0.9982</td><td>0.001077</td><td>0.001086</td><td>0.0</td></tr>
          <tr><td>beta[4]</td><td>0.99885</td><td>0.99884</td><td>0.001013</td><td>0.001019</td><td>0.0</td></tr>
          <tr><td>beta[5]</td><td>0.9986</td><td>0.99859</td><td>0.0009718</td><td>0.000978</td><td>0.0</td></tr>
          <tr><td>sigma</td><td>1.0454</td><td>1.0423</td><td>0.07363</td><td>0.0767</td><td>0.003</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-sblrc-blr" style="height:350px;"></div></div>
        <div id="code-sblrc-blr"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">earnings-earn_height</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>3</td><td>3</td><td>1.1s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0039</span></td>
      <td><button class="pdb-inspect-btn" data-target="earnings-earn_height">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-earnings-earn_height" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>-61048.0</td><td>-61285.0</td><td>9615.0</td><td>9668.0</td><td>0.0039</td></tr>
          <tr><td>beta[2]</td><td>1258.2</td><td>1261.8</td><td>143.6</td><td>144.2</td><td>0.0029</td></tr>
          <tr><td>sigma</td><td>18882.0</td><td>18887.0</td><td>386.5</td><td>385.7</td><td>0.0003</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-earnings-earn_height" style="height:350px;"></div></div>
        <div id="code-earnings-earn_height"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">kidiq-kidscore_momiq</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>3</td><td>3</td><td>1.0s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0043</span></td>
      <td><button class="pdb-inspect-btn" data-target="kidiq-kidscore_momiq">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-kidiq-kidscore_momiq" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>25.804</td><td>25.917</td><td>5.893</td><td>5.969</td><td>0.0043</td></tr>
          <tr><td>beta[2]</td><td>0.60961</td><td>0.60863</td><td>0.05855</td><td>0.05898</td><td>0.0016</td></tr>
          <tr><td>sigma</td><td>18.281</td><td>18.276</td><td>0.6277</td><td>0.624</td><td>0.0003</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-kidiq-kidscore_momiq" style="height:350px;"></div></div>
        <div id="code-kidiq-kidscore_momiq"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">arK-arK</td>
      <td><span class="pdb-cat" style="background:rgba(88,166,255,0.15);color:#58a6ff">Time Series</span></td>
      <td>7</td><td>7</td><td>1.3s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0266</span></td>
      <td><button class="pdb-inspect-btn" data-target="arK-arK">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-arK-arK" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>alpha</td><td>-0.00083356</td><td>-0.00071865</td><td>0.01092</td><td>0.01071</td><td>0.0107</td></tr>
          <tr><td>beta[1]</td><td>0.69321</td><td>0.69216</td><td>0.07197</td><td>0.07055</td><td>0.0015</td></tr>
          <tr><td>beta[2]</td><td>0.43936</td><td>0.43904</td><td>0.08896</td><td>0.08731</td><td>0.0007</td></tr>
          <tr><td>beta[3]</td><td>0.10481</td><td>0.10582</td><td>0.09118</td><td>0.09308</td><td>0.0095</td></tr>
          <tr><td>beta[4]</td><td>-0.037725</td><td>-0.035435</td><td>0.08731</td><td>0.08604</td><td>0.0266</td></tr>
          <tr><td>beta[5]</td><td>-0.30008</td><td>-0.30151</td><td>0.07102</td><td>0.06988</td><td>0.0047</td></tr>
          <tr><td>sigma</td><td>0.15049</td><td>0.15057</td><td>0.007872</td><td>0.007775</td><td>0.0005</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-arK-arK" style="height:350px;"></div></div>
        <div id="code-arK-arK"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">low_dim_gauss_mix-low_dim_gauss_mix</td>
      <td><span class="pdb-cat" style="background:rgba(210,153,34,0.15);color:#d29922">Mixture</span></td>
      <td>5</td><td>5</td><td>2.7s</td>
      <td><span class="pdb-badge pdb-badge-pass">&lt;0.001</span></td>
      <td><button class="pdb-inspect-btn" data-target="low_dim_gauss_mix-low_dim_gauss_mix">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-low_dim_gauss_mix-low_dim_gauss_mix" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>mu[1]</td><td>-2.7337</td><td>-2.7335</td><td>0.04191</td><td>0.04205</td><td>0.0001</td></tr>
          <tr><td>mu[2]</td><td>2.8705</td><td>2.8698</td><td>0.05503</td><td>0.0546</td><td>0.0002</td></tr>
          <tr><td>sigma[1]</td><td>1.0284</td><td>1.0281</td><td>0.03119</td><td>0.03144</td><td>0.0003</td></tr>
          <tr><td>sigma[2]</td><td>1.0236</td><td>1.0238</td><td>0.04047</td><td>0.04048</td><td>0.0002</td></tr>
          <tr><td>theta</td><td>0.6218</td><td>0.62155</td><td>0.01522</td><td>0.01548</td><td>0.0004</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-low_dim_gauss_mix-low_dim_gauss_mix" style="height:350px;"></div></div>
        <div id="code-low_dim_gauss_mix-low_dim_gauss_mix"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">earnings-log10earn_height</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>3</td><td>3</td><td>2.5s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0049</span></td>
      <td><button class="pdb-inspect-btn" data-target="earnings-log10earn_height">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-earnings-log10earn_height" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>2.5189</td><td>2.5105</td><td>0.1921</td><td>0.1962</td><td>0.0033</td></tr>
          <tr><td>beta[2]</td><td>0.025401</td><td>0.025526</td><td>0.00287</td><td>0.002925</td><td>0.0049</td></tr>
          <tr><td>sigma</td><td>0.38804</td><td>0.38829</td><td>0.008034</td><td>0.007956</td><td>0.0006</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-earnings-log10earn_height" style="height:350px;"></div></div>
        <div id="code-earnings-log10earn_height"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">earnings-logearn_height</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>3</td><td>3</td><td>0.9s</td>
      <td><span class="pdb-badge pdb-badge-pass">&lt;0.001</span></td>
      <td><button class="pdb-inspect-btn" data-target="earnings-logearn_height">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-earnings-logearn_height" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>5.783</td><td>5.7817</td><td>0.4379</td><td>0.4548</td><td>0.0002</td></tr>
          <tr><td>beta[2]</td><td>0.058746</td><td>0.058772</td><td>0.00653</td><td>0.006782</td><td>0.0004</td></tr>
          <tr><td>sigma</td><td>0.89346</td><td>0.89396</td><td>0.0182</td><td>0.01839</td><td>0.0006</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-earnings-logearn_height" style="height:350px;"></div></div>
        <div id="code-earnings-logearn_height"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">earnings-logearn_height_male</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>4</td><td>4</td><td>1.8s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0158</span></td>
      <td><button class="pdb-inspect-btn" data-target="earnings-logearn_height_male">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-earnings-logearn_height_male" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>8.1363</td><td>8.1577</td><td>0.5977</td><td>0.598</td><td>0.0026</td></tr>
          <tr><td>beta[2]</td><td>0.020903</td><td>0.020577</td><td>0.009236</td><td>0.009244</td><td>0.0158</td></tr>
          <tr><td>beta[3]</td><td>0.4224</td><td>0.42386</td><td>0.07064</td><td>0.07258</td><td>0.0034</td></tr>
          <tr><td>sigma</td><td>0.88121</td><td>0.88182</td><td>0.01833</td><td>0.01803</td><td>0.0007</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-earnings-logearn_height_male" style="height:350px;"></div></div>
        <div id="code-earnings-logearn_height_male"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">earnings-logearn_interaction</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>5</td><td>5</td><td>2.4s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0151</span></td>
      <td><button class="pdb-inspect-btn" data-target="earnings-logearn_interaction">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-earnings-logearn_interaction" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>8.3799</td><td>8.39</td><td>0.8377</td><td>0.8486</td><td>0.0012</td></tr>
          <tr><td>beta[2]</td><td>0.017142</td><td>0.016986</td><td>0.01296</td><td>0.01312</td><td>0.0092</td></tr>
          <tr><td>beta[3]</td><td>-0.058822</td><td>-0.077613</td><td>1.238</td><td>1.259</td><td>0.0149</td></tr>
          <tr><td>beta[4]</td><td>0.0071437</td><td>0.0074247</td><td>0.01835</td><td>0.01866</td><td>0.0151</td></tr>
          <tr><td>sigma</td><td>0.88265</td><td>0.882</td><td>0.01782</td><td>0.01833</td><td>0.0007</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-earnings-logearn_interaction" style="height:350px;"></div></div>
        <div id="code-earnings-logearn_interaction"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">earnings-logearn_interaction_z</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>5</td><td>5</td><td>0.4s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0079</span></td>
      <td><button class="pdb-inspect-btn" data-target="earnings-logearn_interaction_z">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-earnings-logearn_interaction_z" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>9.5265</td><td>9.5255</td><td>0.04554</td><td>0.04493</td><td>0.0001</td></tr>
          <tr><td>beta[2]</td><td>0.065321</td><td>0.064812</td><td>0.05005</td><td>0.0497</td><td>0.0079</td></tr>
          <tr><td>beta[3]</td><td>0.4183</td><td>0.42023</td><td>0.07285</td><td>0.07329</td><td>0.0046</td></tr>
          <tr><td>beta[4]</td><td>0.029835</td><td>0.029754</td><td>0.07089</td><td>0.07139</td><td>0.0011</td></tr>
          <tr><td>sigma</td><td>0.88213</td><td>0.88185</td><td>0.01806</td><td>0.01794</td><td>0.0003</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-earnings-logearn_interaction_z" style="height:350px;"></div></div>
        <div id="code-earnings-logearn_interaction_z"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">earnings-logearn_logheight_male</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>4</td><td>4</td><td>0.4s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0046</span></td>
      <td><button class="pdb-inspect-btn" data-target="earnings-logearn_logheight_male">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-earnings-logearn_logheight_male" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>3.6286</td><td>3.6119</td><td>2.628</td><td>2.587</td><td>0.0046</td></tr>
          <tr><td>beta[2]</td><td>1.4059</td><td>1.4099</td><td>0.6302</td><td>0.6206</td><td>0.0029</td></tr>
          <tr><td>beta[3]</td><td>0.42177</td><td>0.42107</td><td>0.07168</td><td>0.07177</td><td>0.0017</td></tr>
          <tr><td>sigma</td><td>0.88158</td><td>0.88192</td><td>0.0184</td><td>0.01805</td><td>0.0004</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-earnings-logearn_logheight_male" style="height:350px;"></div></div>
        <div id="code-earnings-logearn_logheight_male"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">mesquite-mesquite</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>8</td><td>8</td><td>0.8s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0245</span></td>
      <td><button class="pdb-inspect-btn" data-target="mesquite-mesquite">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-mesquite-mesquite" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>-728.79</td><td>-727.04</td><td>153.2</td><td>152.0</td><td>0.0024</td></tr>
          <tr><td>beta[2]</td><td>191.62</td><td>187.04</td><td>116.5</td><td>117.7</td><td>0.0245</td></tr>
          <tr><td>beta[3]</td><td>371.06</td><td>373.7</td><td>130.8</td><td>130.8</td><td>0.0071</td></tr>
          <tr><td>beta[4]</td><td>351.64</td><td>355.61</td><td>221.3</td><td>221.3</td><td>0.0112</td></tr>
          <tr><td>beta[5]</td><td>-100.73</td><td>-101.69</td><td>193.0</td><td>192.8</td><td>0.005</td></tr>
          <tr><td>beta[6]</td><td>131.25</td><td>132.06</td><td>36.07</td><td>35.97</td><td>0.0062</td></tr>
          <tr><td>beta[7]</td><td>-363.1</td><td>-365.33</td><td>105.2</td><td>105.2</td><td>0.0061</td></tr>
          <tr><td>sigma</td><td>278.56</td><td>277.76</td><td>33.1</td><td>32.48</td><td>0.0029</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-mesquite-mesquite" style="height:350px;"></div></div>
        <div id="code-mesquite-mesquite"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">mesquite-logmesquite</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>8</td><td>8</td><td>0.1s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0114</span></td>
      <td><button class="pdb-inspect-btn" data-target="mesquite-logmesquite">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-mesquite-logmesquite" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>5.3527</td><td>5.3504</td><td>0.1764</td><td>0.1778</td><td>0.0004</td></tr>
          <tr><td>beta[2]</td><td>0.39404</td><td>0.39857</td><td>0.2915</td><td>0.2932</td><td>0.0114</td></tr>
          <tr><td>beta[3]</td><td>1.1512</td><td>1.1492</td><td>0.219</td><td>0.2179</td><td>0.0018</td></tr>
          <tr><td>beta[4]</td><td>0.37339</td><td>0.37721</td><td>0.2859</td><td>0.293</td><td>0.0101</td></tr>
          <tr><td>beta[5]</td><td>0.39364</td><td>0.39004</td><td>0.3201</td><td>0.3284</td><td>0.0092</td></tr>
          <tr><td>beta[6]</td><td>0.11</td><td>0.10925</td><td>0.1309</td><td>0.1268</td><td>0.0059</td></tr>
          <tr><td>beta[7]</td><td>-0.58578</td><td>-0.58467</td><td>0.1336</td><td>0.1342</td><td>0.0019</td></tr>
          <tr><td>sigma</td><td>0.34045</td><td>0.34068</td><td>0.04038</td><td>0.04009</td><td>0.0007</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-mesquite-logmesquite" style="height:350px;"></div></div>
        <div id="code-mesquite-logmesquite"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">mesquite-logmesquite_logva</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>5</td><td>5</td><td>0.1s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0222</span></td>
      <td><button class="pdb-inspect-btn" data-target="mesquite-logmesquite_logva">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-mesquite-logmesquite_logva" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>5.2239</td><td>5.2241</td><td>0.09219</td><td>0.09272</td><td>0.0</td></tr>
          <tr><td>beta[2]</td><td>0.61685</td><td>0.61223</td><td>0.2025</td><td>0.2002</td><td>0.0075</td></tr>
          <tr><td>beta[3]</td><td>0.28591</td><td>0.29242</td><td>0.2511</td><td>0.2482</td><td>0.0222</td></tr>
          <tr><td>beta[4]</td><td>-0.52627</td><td>-0.52732</td><td>0.1215</td><td>0.1189</td><td>0.002</td></tr>
          <tr><td>sigma</td><td>0.34787</td><td>0.34791</td><td>0.03902</td><td>0.03949</td><td>0.0001</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-mesquite-logmesquite_logva" style="height:350px;"></div></div>
        <div id="code-mesquite-logmesquite_logva"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">mesquite-logmesquite_logvas</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>8</td><td>8</td><td>0.1s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0266</span></td>
      <td><button class="pdb-inspect-btn" data-target="mesquite-logmesquite_logvas">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-mesquite-logmesquite_logvas" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>5.3558</td><td>5.3515</td><td>0.1762</td><td>0.1774</td><td>0.0008</td></tr>
          <tr><td>beta[2]</td><td>0.38415</td><td>0.37589</td><td>0.2938</td><td>0.29</td><td>0.022</td></tr>
          <tr><td>beta[3]</td><td>0.38687</td><td>0.39744</td><td>0.307</td><td>0.3029</td><td>0.0266</td></tr>
          <tr><td>beta[4]</td><td>-0.37959</td><td>-0.37489</td><td>0.2421</td><td>0.2404</td><td>0.0125</td></tr>
          <tr><td>beta[5]</td><td>0.38845</td><td>0.38936</td><td>0.3237</td><td>0.3291</td><td>0.0024</td></tr>
          <tr><td>beta[6]</td><td>0.10873</td><td>0.11004</td><td>0.1293</td><td>0.1262</td><td>0.0103</td></tr>
          <tr><td>beta[7]</td><td>-0.58475</td><td>-0.58471</td><td>0.1326</td><td>0.1332</td><td>0.0001</td></tr>
          <tr><td>sigma</td><td>0.34082</td><td>0.34076</td><td>0.0407</td><td>0.04034</td><td>0.0002</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-mesquite-logmesquite_logvas" style="height:350px;"></div></div>
        <div id="code-mesquite-logmesquite_logvas"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">mesquite-logmesquite_logvash</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>7</td><td>7</td><td>0.6s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0148</span></td>
      <td><button class="pdb-inspect-btn" data-target="mesquite-logmesquite_logvash">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-mesquite-logmesquite_logvash" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>5.3081</td><td>5.3099</td><td>0.1696</td><td>0.1697</td><td>0.0003</td></tr>
          <tr><td>beta[2]</td><td>0.38157</td><td>0.38718</td><td>0.2973</td><td>0.2865</td><td>0.0145</td></tr>
          <tr><td>beta[3]</td><td>0.41535</td><td>0.40964</td><td>0.3097</td><td>0.2999</td><td>0.0139</td></tr>
          <tr><td>beta[4]</td><td>-0.31658</td><td>-0.31746</td><td>0.2267</td><td>0.2284</td><td>0.0028</td></tr>
          <tr><td>beta[5]</td><td>0.42971</td><td>0.42346</td><td>0.3234</td><td>0.3214</td><td>0.0148</td></tr>
          <tr><td>beta[6]</td><td>-0.53729</td><td>-0.53855</td><td>0.1248</td><td>0.1226</td><td>0.0023</td></tr>
          <tr><td>sigma</td><td>0.33993</td><td>0.33939</td><td>0.03994</td><td>0.03933</td><td>0.0016</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-mesquite-logmesquite_logvash" style="height:350px;"></div></div>
        <div id="code-mesquite-logmesquite_logvash"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">mesquite-logmesquite_logvolume</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>3</td><td>3</td><td>0.0s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0028</span></td>
      <td><button class="pdb-inspect-btn" data-target="mesquite-logmesquite_logvolume">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-mesquite-logmesquite_logvolume" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>5.1691</td><td>5.1708</td><td>0.08637</td><td>0.08642</td><td>0.0003</td></tr>
          <tr><td>beta[2]</td><td>0.72239</td><td>0.72201</td><td>0.05772</td><td>0.0562</td><td>0.0005</td></tr>
          <tr><td>sigma</td><td>0.42546</td><td>0.42667</td><td>0.04764</td><td>0.04779</td><td>0.0028</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-mesquite-logmesquite_logvolume" style="height:350px;"></div></div>
        <div id="code-mesquite-logmesquite_logvolume"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">nes1972-nes</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>10</td><td>10</td><td>1.7s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0181</span></td>
      <td><button class="pdb-inspect-btn" data-target="nes1972-nes">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-nes1972-nes" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>1.7752</td><td>1.7744</td><td>0.4197</td><td>0.4135</td><td>0.0005</td></tr>
          <tr><td>beta[2]</td><td>0.48441</td><td>0.48395</td><td>0.04323</td><td>0.04198</td><td>0.001</td></tr>
          <tr><td>beta[3]</td><td>-1.1084</td><td>-1.1065</td><td>0.1925</td><td>0.1939</td><td>0.0017</td></tr>
          <tr><td>beta[4]</td><td>-0.18818</td><td>-0.18844</td><td>0.1436</td><td>0.1423</td><td>0.0014</td></tr>
          <tr><td>beta[5]</td><td>-0.045812</td><td>-0.048339</td><td>0.1364</td><td>0.1395</td><td>0.0181</td></tr>
          <tr><td>beta[6]</td><td>0.51213</td><td>0.51543</td><td>0.1825</td><td>0.185</td><td>0.0064</td></tr>
          <tr><td>beta[7]</td><td>0.29652</td><td>0.29722</td><td>0.05938</td><td>0.06031</td><td>0.0024</td></tr>
          <tr><td>beta[8]</td><td>-0.0055219</td><td>-0.0055951</td><td>0.104</td><td>0.1034</td><td>0.0007</td></tr>
          <tr><td>beta[9]</td><td>0.16124</td><td>0.16073</td><td>0.05145</td><td>0.0527</td><td>0.0032</td></tr>
          <tr><td>sigma</td><td>1.8839</td><td>1.8823</td><td>0.03679</td><td>0.0369</td><td>0.0009</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-nes1972-nes" style="height:350px;"></div></div>
        <div id="code-nes1972-nes"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">nes1976-nes</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>10</td><td>10</td><td>1.0s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0095</span></td>
      <td><button class="pdb-inspect-btn" data-target="nes1976-nes">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-nes1976-nes" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>0.98823</td><td>0.98186</td><td>0.4294</td><td>0.4246</td><td>0.0065</td></tr>
          <tr><td>beta[2]</td><td>0.58697</td><td>0.58647</td><td>0.04029</td><td>0.0408</td><td>0.0008</td></tr>
          <tr><td>beta[3]</td><td>-1.1013</td><td>-1.0968</td><td>0.1998</td><td>0.1931</td><td>0.0041</td></tr>
          <tr><td>beta[4]</td><td>-0.038767</td><td>-0.037649</td><td>0.1444</td><td>0.1472</td><td>0.0076</td></tr>
          <tr><td>beta[5]</td><td>-0.059784</td><td>-0.05904</td><td>0.1411</td><td>0.1434</td><td>0.0052</td></tr>
          <tr><td>beta[6]</td><td>0.44534</td><td>0.44961</td><td>0.1786</td><td>0.1866</td><td>0.0095</td></tr>
          <tr><td>beta[7]</td><td>0.27841</td><td>0.27781</td><td>0.05992</td><td>0.05937</td><td>0.0022</td></tr>
          <tr><td>beta[8]</td><td>0.13365</td><td>0.13459</td><td>0.1052</td><td>0.104</td><td>0.007</td></tr>
          <tr><td>beta[9]</td><td>0.17035</td><td>0.17108</td><td>0.05729</td><td>0.0568</td><td>0.0042</td></tr>
          <tr><td>sigma</td><td>1.7864</td><td>1.787</td><td>0.03697</td><td>0.03738</td><td>0.0003</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-nes1976-nes" style="height:350px;"></div></div>
        <div id="code-nes1976-nes"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">nes1980-nes</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>10</td><td>10</td><td>0.7s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0235</span></td>
      <td><button class="pdb-inspect-btn" data-target="nes1980-nes">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-nes1980-nes" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>1.6789</td><td>1.6724</td><td>0.5535</td><td>0.5657</td><td>0.0039</td></tr>
          <tr><td>beta[2]</td><td>0.60487</td><td>0.604</td><td>0.04961</td><td>0.05057</td><td>0.0014</td></tr>
          <tr><td>beta[3]</td><td>-1.2837</td><td>-1.2815</td><td>0.2402</td><td>0.2489</td><td>0.0018</td></tr>
          <tr><td>beta[4]</td><td>-0.14477</td><td>-0.14491</td><td>0.1958</td><td>0.1941</td><td>0.0007</td></tr>
          <tr><td>beta[5]</td><td>-0.38378</td><td>-0.38452</td><td>0.1996</td><td>0.1977</td><td>0.0019</td></tr>
          <tr><td>beta[6]</td><td>0.019689</td><td>0.024357</td><td>0.2261</td><td>0.2328</td><td>0.0201</td></tr>
          <tr><td>beta[7]</td><td>0.09548</td><td>0.095138</td><td>0.08188</td><td>0.08435</td><td>0.0036</td></tr>
          <tr><td>beta[8]</td><td>0.024331</td><td>0.027643</td><td>0.139</td><td>0.1409</td><td>0.0235</td></tr>
          <tr><td>beta[9]</td><td>0.22793</td><td>0.2289</td><td>0.07145</td><td>0.07178</td><td>0.0043</td></tr>
          <tr><td>sigma</td><td>1.8278</td><td>1.8276</td><td>0.04885</td><td>0.04906</td><td>0.0001</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-nes1980-nes" style="height:350px;"></div></div>
        <div id="code-nes1980-nes"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">nes1984-nes</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>10</td><td>10</td><td>1.0s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0223</span></td>
      <td><button class="pdb-inspect-btn" data-target="nes1984-nes">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-nes1984-nes" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>2.2975</td><td>2.2902</td><td>0.4122</td><td>0.4199</td><td>0.0032</td></tr>
          <tr><td>beta[2]</td><td>0.62649</td><td>0.62656</td><td>0.03973</td><td>0.04027</td><td>0.0001</td></tr>
          <tr><td>beta[3]</td><td>-1.4858</td><td>-1.4831</td><td>0.1857</td><td>0.1896</td><td>0.0018</td></tr>
          <tr><td>beta[4]</td><td>-0.23025</td><td>-0.23163</td><td>0.1448</td><td>0.1467</td><td>0.0059</td></tr>
          <tr><td>beta[5]</td><td>-0.6664</td><td>-0.66416</td><td>0.1566</td><td>0.1612</td><td>0.0034</td></tr>
          <tr><td>beta[6]</td><td>-0.24644</td><td>-0.24371</td><td>0.1864</td><td>0.1928</td><td>0.0112</td></tr>
          <tr><td>beta[7]</td><td>0.072681</td><td>0.072782</td><td>0.06618</td><td>0.06772</td><td>0.0014</td></tr>
          <tr><td>beta[8]</td><td>-0.015737</td><td>-0.013335</td><td>0.1088</td><td>0.1077</td><td>0.0223</td></tr>
          <tr><td>beta[9]</td><td>0.22471</td><td>0.2245</td><td>0.05681</td><td>0.0578</td><td>0.0009</td></tr>
          <tr><td>sigma</td><td>1.8852</td><td>1.8846</td><td>0.03788</td><td>0.03824</td><td>0.0003</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-nes1984-nes" style="height:350px;"></div></div>
        <div id="code-nes1984-nes"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">nes1988-nes</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>10</td><td>10</td><td>0.9s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0148</span></td>
      <td><button class="pdb-inspect-btn" data-target="nes1988-nes">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-nes1988-nes" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>3.1247</td><td>3.1268</td><td>0.4435</td><td>0.4475</td><td>0.0007</td></tr>
          <tr><td>beta[2]</td><td>0.62211</td><td>0.62165</td><td>0.04035</td><td>0.04069</td><td>0.0007</td></tr>
          <tr><td>beta[3]</td><td>-1.7305</td><td>-1.7315</td><td>0.1729</td><td>0.1776</td><td>0.0005</td></tr>
          <tr><td>beta[4]</td><td>-0.3125</td><td>-0.30948</td><td>0.1556</td><td>0.155</td><td>0.0097</td></tr>
          <tr><td>beta[5]</td><td>-0.45367</td><td>-0.4538</td><td>0.1669</td><td>0.1666</td><td>0.0003</td></tr>
          <tr><td>beta[6]</td><td>-0.40276</td><td>-0.39956</td><td>0.1986</td><td>0.1952</td><td>0.008</td></tr>
          <tr><td>beta[7]</td><td>0.14355</td><td>0.14408</td><td>0.06673</td><td>0.06663</td><td>0.0037</td></tr>
          <tr><td>beta[8]</td><td>-0.078882</td><td>-0.080545</td><td>0.113</td><td>0.1124</td><td>0.0148</td></tr>
          <tr><td>beta[9]</td><td>0.064115</td><td>0.064067</td><td>0.05978</td><td>0.05999</td><td>0.0007</td></tr>
          <tr><td>sigma</td><td>1.8631</td><td>1.8637</td><td>0.04052</td><td>0.03939</td><td>0.0003</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-nes1988-nes" style="height:350px;"></div></div>
        <div id="code-nes1988-nes"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">nes1992-nes</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>10</td><td>10</td><td>1.1s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0146</span></td>
      <td><button class="pdb-inspect-btn" data-target="nes1992-nes">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-nes1992-nes" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>1.5212</td><td>1.5171</td><td>0.3771</td><td>0.369</td><td>0.0027</td></tr>
          <tr><td>beta[2]</td><td>0.70751</td><td>0.70718</td><td>0.0347</td><td>0.03424</td><td>0.0005</td></tr>
          <tr><td>beta[3]</td><td>-1.3502</td><td>-1.3473</td><td>0.1533</td><td>0.1532</td><td>0.0022</td></tr>
          <tr><td>beta[4]</td><td>-0.21202</td><td>-0.21154</td><td>0.1448</td><td>0.1462</td><td>0.0023</td></tr>
          <tr><td>beta[5]</td><td>-0.50591</td><td>-0.50474</td><td>0.157</td><td>0.1559</td><td>0.0023</td></tr>
          <tr><td>beta[6]</td><td>-0.41482</td><td>-0.4119</td><td>0.1673</td><td>0.1696</td><td>0.0071</td></tr>
          <tr><td>beta[7]</td><td>0.27992</td><td>0.28035</td><td>0.05832</td><td>0.05855</td><td>0.0015</td></tr>
          <tr><td>beta[8]</td><td>-0.069486</td><td>-0.068069</td><td>0.1001</td><td>0.09714</td><td>0.0146</td></tr>
          <tr><td>beta[9]</td><td>0.13316</td><td>0.13286</td><td>0.05192</td><td>0.05103</td><td>0.0023</td></tr>
          <tr><td>sigma</td><td>1.7895</td><td>1.7904</td><td>0.03377</td><td>0.03479</td><td>0.0005</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-nes1992-nes" style="height:350px;"></div></div>
        <div id="code-nes1992-nes"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">nes1996-nes</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>10</td><td>10</td><td>0.9s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0362</span></td>
      <td><button class="pdb-inspect-btn" data-target="nes1996-nes">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-nes1996-nes" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>-0.0054945</td><td>0.003679</td><td>0.4537</td><td>0.4559</td><td>0.0201</td></tr>
          <tr><td>beta[2]</td><td>0.93617</td><td>0.93629</td><td>0.03689</td><td>0.03789</td><td>0.0001</td></tr>
          <tr><td>beta[3]</td><td>-1.2184</td><td>-1.2223</td><td>0.1714</td><td>0.1694</td><td>0.0032</td></tr>
          <tr><td>beta[4]</td><td>-0.026864</td><td>-0.031182</td><td>0.1675</td><td>0.1678</td><td>0.0257</td></tr>
          <tr><td>beta[5]</td><td>-0.27085</td><td>-0.27547</td><td>0.1742</td><td>0.174</td><td>0.0168</td></tr>
          <tr><td>beta[6]</td><td>-0.11085</td><td>-0.11775</td><td>0.19</td><td>0.1906</td><td>0.0362</td></tr>
          <tr><td>beta[7]</td><td>0.25077</td><td>0.25189</td><td>0.06563</td><td>0.06583</td><td>0.0045</td></tr>
          <tr><td>beta[8]</td><td>-0.059809</td><td>-0.060403</td><td>0.1045</td><td>0.1063</td><td>0.0056</td></tr>
          <tr><td>beta[9]</td><td>0.20865</td><td>0.20788</td><td>0.05559</td><td>0.05518</td><td>0.0037</td></tr>
          <tr><td>sigma</td><td>1.6806</td><td>1.68</td><td>0.03692</td><td>0.03722</td><td>0.0003</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-nes1996-nes" style="height:350px;"></div></div>
        <div id="code-nes1996-nes"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">nes2000-nes</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>10</td><td>10</td><td>0.5s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0081</span></td>
      <td><button class="pdb-inspect-btn" data-target="nes2000-nes">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-nes2000-nes" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>0.8063</td><td>0.80461</td><td>0.7352</td><td>0.7378</td><td>0.0021</td></tr>
          <tr><td>beta[2]</td><td>0.79066</td><td>0.78931</td><td>0.06007</td><td>0.05986</td><td>0.0017</td></tr>
          <tr><td>beta[3]</td><td>-1.0799</td><td>-1.0773</td><td>0.2895</td><td>0.2893</td><td>0.0024</td></tr>
          <tr><td>beta[4]</td><td>-0.45297</td><td>-0.45357</td><td>0.2934</td><td>0.2932</td><td>0.0013</td></tr>
          <tr><td>beta[5]</td><td>-0.71806</td><td>-0.71844</td><td>0.2998</td><td>0.2968</td><td>0.0005</td></tr>
          <tr><td>beta[6]</td><td>-0.48605</td><td>-0.48284</td><td>0.3273</td><td>0.3273</td><td>0.0066</td></tr>
          <tr><td>beta[7]</td><td>0.24497</td><td>0.24471</td><td>0.1075</td><td>0.1072</td><td>0.0011</td></tr>
          <tr><td>beta[8]</td><td>-0.094009</td><td>-0.09264</td><td>0.1733</td><td>0.1693</td><td>0.0081</td></tr>
          <tr><td>beta[9]</td><td>0.2358</td><td>0.23647</td><td>0.08616</td><td>0.0874</td><td>0.0028</td></tr>
          <tr><td>sigma</td><td>1.788</td><td>1.7861</td><td>0.05829</td><td>0.05829</td><td>0.001</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-nes2000-nes" style="height:350px;"></div></div>
        <div id="code-nes2000-nes"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">kidiq_with_mom_work-kidscore_interaction_c</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>5</td><td>5</td><td>0.2s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0234</span></td>
      <td><button class="pdb-inspect-btn" data-target="kidiq_with_mom_work-kidscore_interaction_c">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-kidiq_with_mom_work-kidscore_interaction_c" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>87.634</td><td>87.639</td><td>0.9214</td><td>0.9056</td><td>0.0001</td></tr>
          <tr><td>beta[2]</td><td>2.9278</td><td>2.8608</td><td>2.447</td><td>2.412</td><td>0.0234</td></tr>
          <tr><td>beta[3]</td><td>0.5886</td><td>0.58856</td><td>0.05956</td><td>0.06062</td><td>0.0001</td></tr>
          <tr><td>beta[4]</td><td>-0.48388</td><td>-0.48316</td><td>0.1661</td><td>0.1625</td><td>0.0015</td></tr>
          <tr><td>sigma</td><td>18.031</td><td>18.015</td><td>0.6246</td><td>0.6135</td><td>0.0009</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-kidiq_with_mom_work-kidscore_interaction_c" style="height:350px;"></div></div>
        <div id="code-kidiq_with_mom_work-kidscore_interaction_c"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">kidiq_with_mom_work-kidscore_interaction_c2</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>5</td><td>5</td><td>0.2s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0041</span></td>
      <td><button class="pdb-inspect-btn" data-target="kidiq_with_mom_work-kidscore_interaction_c2">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-kidiq_with_mom_work-kidscore_interaction_c2" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>86.808</td><td>86.816</td><td>1.251</td><td>1.215</td><td>0.0001</td></tr>
          <tr><td>beta[2]</td><td>2.8485</td><td>2.8552</td><td>2.479</td><td>2.459</td><td>0.0023</td></tr>
          <tr><td>beta[3]</td><td>0.72618</td><td>0.72729</td><td>0.08312</td><td>0.08145</td><td>0.0015</td></tr>
          <tr><td>beta[4]</td><td>-0.48421</td><td>-0.48223</td><td>0.167</td><td>0.1642</td><td>0.0041</td></tr>
          <tr><td>sigma</td><td>18.014</td><td>18.023</td><td>0.612</td><td>0.6249</td><td>0.0005</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-kidiq_with_mom_work-kidscore_interaction_c2" style="height:350px;"></div></div>
        <div id="code-kidiq_with_mom_work-kidscore_interaction_c2"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">kidiq_with_mom_work-kidscore_interaction_z</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>5</td><td>5</td><td>0.2s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0229</span></td>
      <td><button class="pdb-inspect-btn" data-target="kidiq_with_mom_work-kidscore_interaction_z">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-kidiq_with_mom_work-kidscore_interaction_z" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>87.641</td><td>87.649</td><td>0.9117</td><td>0.9106</td><td>0.0001</td></tr>
          <tr><td>beta[2]</td><td>2.3756</td><td>2.3224</td><td>2.03</td><td>2.018</td><td>0.0229</td></tr>
          <tr><td>beta[3]</td><td>17.624</td><td>17.636</td><td>1.859</td><td>1.82</td><td>0.0007</td></tr>
          <tr><td>beta[4]</td><td>-11.974</td><td>-11.916</td><td>4.027</td><td>3.971</td><td>0.0049</td></tr>
          <tr><td>sigma</td><td>18.018</td><td>18.023</td><td>0.6237</td><td>0.6126</td><td>0.0002</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-kidiq_with_mom_work-kidscore_interaction_z" style="height:350px;"></div></div>
        <div id="code-kidiq_with_mom_work-kidscore_interaction_z"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">kidiq_with_mom_work-kidscore_mom_work</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>5</td><td>5</td><td>0.2s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0173</span></td>
      <td><button class="pdb-inspect-btn" data-target="kidiq_with_mom_work-kidscore_mom_work">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-kidiq_with_mom_work-kidscore_mom_work" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>82.036</td><td>82.006</td><td>2.352</td><td>2.328</td><td>0.0004</td></tr>
          <tr><td>beta[2]</td><td>3.8173</td><td>3.8844</td><td>3.122</td><td>3.129</td><td>0.0173</td></tr>
          <tr><td>beta[3]</td><td>11.496</td><td>11.533</td><td>3.654</td><td>3.567</td><td>0.0032</td></tr>
          <tr><td>beta[4]</td><td>5.1791</td><td>5.2015</td><td>2.735</td><td>2.716</td><td>0.0043</td></tr>
          <tr><td>sigma</td><td>20.286</td><td>20.293</td><td>0.6941</td><td>0.6946</td><td>0.0004</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-kidiq_with_mom_work-kidscore_mom_work" style="height:350px;"></div></div>
        <div id="code-kidiq_with_mom_work-kidscore_mom_work"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">sblri-blr</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>6</td><td>6</td><td>0.1s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0064</span></td>
      <td><button class="pdb-inspect-btn" data-target="sblri-blr">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-sblri-blr" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>0.99949</td><td>0.99947</td><td>0.0009577</td><td>0.000974</td><td>0.0</td></tr>
          <tr><td>beta[2]</td><td>1.0002</td><td>1.0002</td><td>0.001165</td><td>0.001154</td><td>0.0</td></tr>
          <tr><td>beta[3]</td><td>1.0004</td><td>1.0004</td><td>0.0009593</td><td>0.0009581</td><td>0.0</td></tr>
          <tr><td>beta[4]</td><td>1.0011</td><td>1.0011</td><td>0.001086</td><td>0.00106</td><td>0.0</td></tr>
          <tr><td>beta[5]</td><td>1.0016</td><td>1.0016</td><td>0.001055</td><td>0.001048</td><td>0.0</td></tr>
          <tr><td>sigma</td><td>0.96879</td><td>0.96263</td><td>0.07046</td><td>0.07118</td><td>0.0064</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-sblri-blr" style="height:350px;"></div></div>
        <div id="code-sblri-blr"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">kidiq-kidscore_interaction</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>5</td><td>5</td><td>1.3s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0251</span></td>
      <td><button class="pdb-inspect-btn" data-target="kidiq-kidscore_interaction">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-kidiq-kidscore_interaction" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>-11.702</td><td>-11.359</td><td>13.65</td><td>13.69</td><td>0.0251</td></tr>
          <tr><td>beta[2]</td><td>51.62</td><td>51.033</td><td>15.33</td><td>15.25</td><td>0.0115</td></tr>
          <tr><td>beta[3]</td><td>0.97078</td><td>0.96741</td><td>0.1474</td><td>0.1476</td><td>0.0035</td></tr>
          <tr><td>beta[4]</td><td>-0.48738</td><td>-0.48159</td><td>0.1622</td><td>0.1613</td><td>0.012</td></tr>
          <tr><td>sigma</td><td>17.982</td><td>17.981</td><td>0.6178</td><td>0.614</td><td>0.0</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-kidiq-kidscore_interaction" style="height:350px;"></div></div>
        <div id="code-kidiq-kidscore_interaction"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">kidiq-kidscore_momhs</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>3</td><td>3</td><td>0.7s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0062</span></td>
      <td><button class="pdb-inspect-btn" data-target="kidiq-kidscore_momhs">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-kidiq-kidscore_momhs" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>77.562</td><td>77.515</td><td>2.089</td><td>2.036</td><td>0.0006</td></tr>
          <tr><td>beta[2]</td><td>11.74</td><td>11.813</td><td>2.373</td><td>2.297</td><td>0.0062</td></tr>
          <tr><td>sigma</td><td>19.85</td><td>19.866</td><td>0.6747</td><td>0.672</td><td>0.0008</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-kidiq-kidscore_momhs" style="height:350px;"></div></div>
        <div id="code-kidiq-kidscore_momhs"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">kidiq-kidscore_momhsiq</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>4</td><td>4</td><td>0.8s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0048</span></td>
      <td><button class="pdb-inspect-btn" data-target="kidiq-kidscore_momhsiq">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-kidiq-kidscore_momhsiq" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>beta[1]</td><td>25.845</td><td>25.794</td><td>5.869</td><td>5.861</td><td>0.002</td></tr>
          <tr><td>beta[2]</td><td>6.0159</td><td>5.9874</td><td>2.235</td><td>2.216</td><td>0.0048</td></tr>
          <tr><td>beta[3]</td><td>0.56225</td><td>0.56299</td><td>0.06039</td><td>0.06047</td><td>0.0013</td></tr>
          <tr><td>sigma</td><td>18.147</td><td>18.139</td><td>0.6298</td><td>0.6185</td><td>0.0004</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-kidiq-kidscore_momhsiq" style="height:350px;"></div></div>
        <div id="code-kidiq-kidscore_momhsiq"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">kilpisjarvi_mod-kilpisjarvi</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>3</td><td>3</td><td>1.7s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0151</span></td>
      <td><button class="pdb-inspect-btn" data-target="kilpisjarvi_mod-kilpisjarvi">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-kilpisjarvi_mod-kilpisjarvi" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>alpha</td><td>-61.628</td><td>-60.712</td><td>29.75</td><td>29.96</td><td>0.0151</td></tr>
          <tr><td>beta</td><td>0.017813</td><td>0.017584</td><td>0.007469</td><td>0.007524</td><td>0.013</td></tr>
          <tr><td>sigma</td><td>1.1284</td><td>1.1317</td><td>0.1038</td><td>0.1078</td><td>0.0029</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-kilpisjarvi_mod-kilpisjarvi" style="height:350px;"></div></div>
        <div id="code-kilpisjarvi_mod-kilpisjarvi"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">diamonds-diamonds</td>
      <td><span class="pdb-cat" style="background:rgba(123,74,142,0.15);color:#7b4a8e">Regression</span></td>
      <td>26</td><td>26</td><td>27.4s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0241</span></td>
      <td><button class="pdb-inspect-btn" data-target="diamonds-diamonds">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-diamonds-diamonds" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>Intercept</td><td>7.788</td><td>7.788</td><td>0.001753</td><td>0.001751</td><td>0.0</td></tr>
          <tr><td>b[10]</td><td>-0.092692</td><td>-0.092654</td><td>0.005702</td><td>0.005557</td><td>0.0004</td></tr>
          <tr><td>b[11]</td><td>-0.012704</td><td>-0.01258</td><td>0.00527</td><td>0.005228</td><td>0.0099</td></tr>
          <tr><td>b[12]</td><td>0.010766</td><td>0.01073</td><td>0.004882</td><td>0.004822</td><td>0.0034</td></tr>
          <tr><td>b[13]</td><td>-0.0014218</td><td>-0.0013726</td><td>0.004675</td><td>0.004537</td><td>0.0109</td></tr>
          <tr><td>b[14]</td><td>0.00077694</td><td>0.00074388</td><td>0.004115</td><td>0.004213</td><td>0.0078</td></tr>
          <tr><td>b[15]</td><td>0.90086</td><td>0.90105</td><td>0.0111</td><td>0.01117</td><td>0.0002</td></tr>
          <tr><td>b[16]</td><td>-0.22067</td><td>-0.22091</td><td>0.01026</td><td>0.01043</td><td>0.0011</td></tr>
          <tr><td>b[17]</td><td>0.13106</td><td>0.13113</td><td>0.008995</td><td>0.008997</td><td>0.0005</td></tr>
          <tr><td>b[18]</td><td>-0.057623</td><td>-0.057782</td><td>0.007104</td><td>0.007029</td><td>0.0028</td></tr>
          <tr><td>b[19]</td><td>0.018188</td><td>0.018178</td><td>0.005642</td><td>0.005722</td><td>0.0006</td></tr>
          <tr><td>b[1]</td><td>6.6551</td><td>6.6599</td><td>0.2432</td><td>0.2509</td><td>0.0007</td></tr>
          <tr><td>b[20]</td><td>-0.00206</td><td>-0.00218</td><td>0.005002</td><td>0.004976</td><td>0.0241</td></tr>
          <tr><td>b[21]</td><td>0.031813</td><td>0.03173</td><td>0.004252</td><td>0.004331</td><td>0.0026</td></tr>
          <tr><td>b[22]</td><td>-6.1066</td><td>-6.1076</td><td>0.2965</td><td>0.2976</td><td>0.0002</td></tr>
          <tr><td>b[23]</td><td>4.6258</td><td>4.6261</td><td>0.2982</td><td>0.2981</td><td>0.0001</td></tr>
          <tr><td>b[24]</td><td>-1.4392</td><td>-1.4408</td><td>0.153</td><td>0.1539</td><td>0.0011</td></tr>
          <tr><td>b[2]</td><td>6.3675</td><td>6.3632</td><td>0.3295</td><td>0.3282</td><td>0.0007</td></tr>
          <tr><td>b[3]</td><td>-4.6866</td><td>-4.6837</td><td>0.3218</td><td>0.321</td><td>0.0006</td></tr>
          <tr><td>b[4]</td><td>1.4472</td><td>1.4468</td><td>0.1384</td><td>0.1413</td><td>0.0003</td></tr>
          <tr><td>b[5]</td><td>0.13451</td><td>0.13436</td><td>0.00748</td><td>0.007457</td><td>0.0011</td></tr>
          <tr><td>b[6]</td><td>-0.040442</td><td>-0.040206</td><td>0.006492</td><td>0.006528</td><td>0.0059</td></tr>
          <tr><td>b[7]</td><td>0.022931</td><td>0.022808</td><td>0.005653</td><td>0.005682</td><td>0.0054</td></tr>
          <tr><td>b[8]</td><td>0.0019185</td><td>0.0019556</td><td>0.004362</td><td>0.004452</td><td>0.0083</td></tr>
          <tr><td>b[9]</td><td>-0.44499</td><td>-0.44485</td><td>0.006227</td><td>0.006072</td><td>0.0003</td></tr>
          <tr><td>sigma</td><td>0.1229</td><td>0.12288</td><td>0.001213</td><td>0.001237</td><td>0.0001</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-diamonds-diamonds" style="height:350px;"></div></div>
        <div id="code-diamonds-diamonds"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">arma-arma11</td>
      <td><span class="pdb-cat" style="background:rgba(88,166,255,0.15);color:#58a6ff">Time Series</span></td>
      <td>4</td><td>4</td><td>1.2s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0126</span></td>
      <td><button class="pdb-inspect-btn" data-target="arma-arma11">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-arma-arma11" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>mu</td><td>0.0069478</td><td>0.0069149</td><td>0.01103</td><td>0.01144</td><td>0.0029</td></tr>
          <tr><td>phi</td><td>0.95733</td><td>0.95701</td><td>0.02305</td><td>0.02286</td><td>0.0003</td></tr>
          <tr><td>sigma</td><td>0.16651</td><td>0.16648</td><td>0.00859</td><td>0.008477</td><td>0.0002</td></tr>
          <tr><td>theta</td><td>-0.034449</td><td>-0.033696</td><td>0.05942</td><td>0.05993</td><td>0.0126</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-arma-arma11" style="height:350px;"></div></div>
        <div id="code-arma-arma11"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">garch-garch11</td>
      <td><span class="pdb-cat" style="background:rgba(88,166,255,0.15);color:#58a6ff">Time Series</span></td>
      <td>4</td><td>4</td><td>1.1s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0237</span></td>
      <td><button class="pdb-inspect-btn" data-target="garch-garch11">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-garch-garch11" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>alpha0</td><td>1.4919</td><td>1.4708</td><td>0.5662</td><td>0.5718</td><td>0.0144</td></tr>
          <tr><td>alpha1</td><td>0.57236</td><td>0.56728</td><td>0.1255</td><td>0.1271</td><td>0.009</td></tr>
          <tr><td>beta1</td><td>0.28607</td><td>0.29302</td><td>0.1222</td><td>0.1248</td><td>0.0237</td></tr>
          <tr><td>mu</td><td>5.0517</td><td>5.05</td><td>0.1229</td><td>0.124</td><td>0.0003</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-garch-garch11" style="height:350px;"></div></div>
        <div id="code-garch-garch11"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">hmm_example-hmm_example</td>
      <td><span class="pdb-cat" style="background:rgba(240,136,62,0.15);color:#f0883e">HMM</span></td>
      <td>4</td><td>6</td><td>1.5s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0047</span></td>
      <td><button class="pdb-inspect-btn" data-target="hmm_example-hmm_example">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-hmm_example-hmm_example" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>mu[1]</td><td>3.0196</td><td>3.0215</td><td>0.2247</td><td>0.2245</td><td>0.0007</td></tr>
          <tr><td>mu[2]</td><td>8.8262</td><td>8.8273</td><td>0.1103</td><td>0.1106</td><td>0.0001</td></tr>
          <tr><td>theta1[1]</td><td>0.66706</td><td>0.66665</td><td>0.1004</td><td>0.1012</td><td>0.0006</td></tr>
          <tr><td>theta1[2]</td><td>0.33294</td><td>0.33335</td><td>0.1004</td><td>0.1012</td><td>0.0013</td></tr>
          <tr><td>theta2[1]</td><td>0.072789</td><td>0.073133</td><td>0.0285</td><td>0.02844</td><td>0.0047</td></tr>
          <tr><td>theta2[2]</td><td>0.92721</td><td>0.92687</td><td>0.0285</td><td>0.02844</td><td>0.0004</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-hmm_example-hmm_example" style="height:350px;"></div></div>
        <div id="code-hmm_example-hmm_example"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">bball_drive_event_0-hmm_drive_0</td>
      <td><span class="pdb-cat" style="background:rgba(240,136,62,0.15);color:#f0883e">HMM</span></td>
      <td>6</td><td>8</td><td>2.6s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0139</span></td>
      <td><button class="pdb-inspect-btn" data-target="bball_drive_event_0-hmm_drive_0">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-bball_drive_event_0-hmm_drive_0" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>lambda[1]</td><td>0.028373</td><td>0.028359</td><td>0.00153</td><td>0.001566</td><td>0.0005</td></tr>
          <tr><td>lambda[2]</td><td>0.075792</td><td>0.075958</td><td>0.009997</td><td>0.01006</td><td>0.0022</td></tr>
          <tr><td>phi[1]</td><td>1.7908</td><td>1.792</td><td>0.0986</td><td>0.1004</td><td>0.0007</td></tr>
          <tr><td>phi[2]</td><td>6.7286</td><td>6.7419</td><td>0.5987</td><td>0.6035</td><td>0.002</td></tr>
          <tr><td>theta1[1]</td><td>0.99096</td><td>0.99091</td><td>0.005243</td><td>0.005198</td><td>0.0001</td></tr>
          <tr><td>theta1[2]</td><td>0.0090441</td><td>0.0090943</td><td>0.005243</td><td>0.005198</td><td>0.0055</td></tr>
          <tr><td>theta2[1]</td><td>0.03477</td><td>0.03526</td><td>0.01971</td><td>0.02007</td><td>0.0139</td></tr>
          <tr><td>theta2[2]</td><td>0.96523</td><td>0.96474</td><td>0.01971</td><td>0.02007</td><td>0.0005</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-bball_drive_event_0-hmm_drive_0" style="height:350px;"></div></div>
        <div id="code-bball_drive_event_0-hmm_drive_0"></div>
      </div></td>
    </tr>
    <tr>
      <td class="pdb-name">bball_drive_event_1-hmm_drive_1</td>
      <td><span class="pdb-cat" style="background:rgba(240,136,62,0.15);color:#f0883e">HMM</span></td>
      <td>6</td><td>8</td><td>2.8s</td>
      <td><span class="pdb-badge pdb-badge-pass">0.0091</span></td>
      <td><button class="pdb-inspect-btn" data-target="bball_drive_event_1-hmm_drive_1">Inspect</button></td>
    </tr>
    <tr class="pdb-detail-row" id="detail-bball_drive_event_1-hmm_drive_1" style="display:none;">
      <td colspan="7"><div class="pdb-detail">
        <div><h4>Parameter Comparison</h4>
        <table class="pdb-param-table"><thead><tr><th>Parameter</th><th>PS Mean</th><th>Ref Mean</th><th>PS Std</th><th>Ref Std</th><th>Rel Err</th></tr></thead><tbody>
          <tr><td>lambda[1]</td><td>2.4278</td><td>2.4281</td><td>0.01145</td><td>0.01139</td><td>0.0001</td></tr>
          <tr><td>lambda[2]</td><td>3.5423</td><td>3.5423</td><td>0.005494</td><td>0.005594</td><td>0.0</td></tr>
          <tr><td>phi[1]</td><td>-2.3444</td><td>-2.3445</td><td>0.01128</td><td>0.01121</td><td>0.0</td></tr>
          <tr><td>phi[2]</td><td>-0.74422</td><td>-0.74431</td><td>0.005526</td><td>0.005581</td><td>0.0001</td></tr>
          <tr><td>theta1[1]</td><td>0.96607</td><td>0.96638</td><td>0.01922</td><td>0.01876</td><td>0.0003</td></tr>
          <tr><td>theta1[2]</td><td>0.033929</td><td>0.033622</td><td>0.01922</td><td>0.01876</td><td>0.0091</td></tr>
          <tr><td>theta2[1]</td><td>0.0089183</td><td>0.0089047</td><td>0.005118</td><td>0.005132</td><td>0.0015</td></tr>
          <tr><td>theta2[2]</td><td>0.99108</td><td>0.9911</td><td>0.005118</td><td>0.005132</td><td>0.0</td></tr>
        </tbody></table></div>
        <div><h4>Mean Scatter</h4><div class="pdb-detail-scatter" id="scatter-bball_drive_event_1-hmm_drive_1" style="height:350px;"></div></div>
        <div id="code-bball_drive_event_1-hmm_drive_1"></div>
      </div></td>
    </tr>
  </tbody>
</table>
</div>

<script setup>
import { onMounted } from 'vue'
import { withBase } from 'vitepress'

onMounted(() => {
  var d = document.createElement('script')
  d.src = withBase('/posteriordb.js')
  d.onload = () => {
    var p = document.createElement('script')
    p.src = 'https://cdn.plot.ly/plotly-2.27.0.min.js'
    p.onload = () => window._pdbBoot()
    document.head.appendChild(p)
  }
  document.head.appendChild(d)
})
</script>
````
