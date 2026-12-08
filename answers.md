# Answers to the Six Questions

## Question 1
AUC is the probability that a randomly drawn holder $i^+$ outscores a non-holder $i^-$: $\Pr(s_{i^+}>s_{i^-})+\frac{1}{2}\Pr(s_{i^+}=s_{i^-})$. Because pairwise comparisons $\mathbb{I}(s_{i^+}>s_{i^-})$ are invariant to any strictly increasing transformation of $s$, only ranks matter, not cosine magnitudes. A non-rank alternative is the **point-biserial correlation** (or mean cosine gap $\bar{s}_{+}-\bar{s}_{-}$), which measures cardinal separation and conviction strength between holders and non-holders. It can mislead when a single outlier investor has an extreme cosine or when vector crowding compresses cosine variance without altering the ordering.

## Question 2
On the 14 perpendicular unit-sphere coordinates ($\|u_{i,\perp}\|_2=\|v_{s,\perp}\|_2=1$), we minimise the masked Frobenius objective:
$$\min_{\|u_{i,\perp}\|_2=\|v_{s,\perp}\|_2=1} \sum_{s\in\mathcal{S}_{\text{warm}}}\sum_{i\in\Omega_s^0}(u_{i,\perp}^\top v_{s,\perp}-\tilde{W}_{i,s})^2 + 0.3\sum_{a\in\mathcal{S}_{\text{cold}}}\sum_{i=1}^{200}(u_{i,\perp}^\top v_{a,\perp}-\tilde{C}_{i,a})^2$$
and pack $(d_1,d_2)$ on the propensity circle. Missing holdings ($R_{i,s}=0$) define the candidate set $\Omega_s^0$: they enter collaborative filtering as zeros, while already-held pairs ($R_{i,s}=1$) are masked out during compression so all 14 dimensions fit unheld rankings. Sixteen dimensions lose fine-grained 4-digit SIC sub-industries and idiosyncratic pair interactions.

## Question 3
**Yes, it can score well on Test 1, but it scores $0.5$ on Test 2.** Give every stock $v_s=(1,0,\dots,0)$ and each investor $i$ a unit vector $u_i=(p_i,\sqrt{1-p_i^2},0,\dots,0)$, where $p_i\in(-1,1)$ measures general IPO participation propensity. Then $\cos(u_i,v_s)=p_i$ ranks active IPO buyers first on every listing, reaching Test 1 AUC of $0.71$–$0.92$ in our 2025 backtests. On Test 2, $\cos(i,A)=\cos(i,B)=p_i$ for all listings $A,B$, so $\cos(i,A)+\cos(j,B)=\cos(i,B)+\cos(j,A)$ always ties ($0.5$). Thus, high Test 1 AUC can reflect marginal buyer activity rather than company-specific fit.

## Question 4
1. **M&A acquirer and strategic partner screening.** Two companies with high stock cosine $\cos(v_A,v_B)$ attract the same institutional clientele and share operational and industry traits, making them natural acquirer-target or joint-venture candidates. Before trusting it, we would want historical M&A deal-completion and announcement-return data testing whether shareholder alignment predicts synergy realisation.
2. **Institutional LP fundraising for asset managers.** Investment managers launching a new fund or co-investment vehicle can use $\cos(u_i,u_j)$ to identify peer institutions with matching portfolio mandates. Before trusting it, we would need LP allocation records, mandate constraints, and liquidity horizons not captured in 13F filings.

## Question 5
1. **Reporting lag and intra-quarter flipping:** Form 13F is a quarter-end snapshot filed up to 45 days late; an investor allocated IPO shares who flips them before quarter-end never appears, while index or ETF rebalancing creates mechanical holdings without fundamental conviction.
2. **Instrument and allocation truncation:** Form 13F omits short positions, swaps, non-US equities, and unfulfilled IPO demand (an investor who subscribed to an oversubscribed deal but received zero allocation looks identical to one who passed).
**Additional evidence:** Bookrunner IPO order-book subscription logs and roadshow 1-on-1 meeting requests would directly measure pre-allocation investor interest.

## Question 6
If every bank adopts similar embedding tools, **relative advantage across banks erodes**, though screening efficiency over manual targeting remains. Because banks would pitch the same top-ranked crossover and growth funds, outreach to high-cosine investors would become congested, lowering response rates and concentrating allocations in consensus deals. **Companies** would face incentives to tailor S-1 prose and SIC positioning toward semantic clusters favoured by model-selected buyers, while **niche issuers** outside major clusters could face higher financing costs. **Investors** flooded with identical pitches would increasingly rely on private relationship channels or contrarian off-model allocations to generate alpha.
