import numpy as np
from scipy import stats

try:
    import statsmodels.api as sm
    HAS_SM = True
except ImportError:
    HAS_SM = False

try:
    import matplotlib.pyplot as plt
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False


def main():
    np.random.seed(13)

    print("=== БЛОК 1: Критерій Пірсона chi2 (затримка API, n=200) ===")
    edges = np.array([60, 75, 90, 105, 120, 135, 150, 165, 180], dtype=float)
    O = np.array([8, 22, 44, 52, 40, 20, 10, 4], dtype=float)
    n1 = int(np.sum(O))
    x_bar1, S1 = 112.5, 21.4

    z_edges = (edges - x_bar1) / S1
    p1 = stats.norm.cdf(z_edges[1:]) - stats.norm.cdf(z_edges[:-1])
    E1 = n1 * p1
    chi2_obs1 = np.sum((O - E1) ** 2 / E1)
    df1 = len(O) - 1 - 2
    chi2_crit1 = stats.chi2.ppf(0.95, df=df1)
    pval1 = 1.0 - stats.chi2.cdf(chi2_obs1, df=df1)

    for i in range(len(O)):
        print(f"[{int(edges[i])}; {int(edges[i+1])}) | O={int(O[i]):<2} | p={p1[i]:.4f} | E={E1[i]:.2f} | (O-E)^2/E={(O[i]-E1[i])**2/E1[i]:.4f}")
    print(f"chi2_obs={chi2_obs1:.4f} | chi2_crit={chi2_crit1:.4f} | df={df1} | p-value={pval1:.4f}")

    print("\n=== БЛОК 2 (Варіант 2: t-тест QuickSort vs MergeSort) ===")
    n_a, mean_a, s_a = 60, 12.4, 2.1
    n_b, mean_b, s_b = 60, 14.1, 1.8
    df2 = n_a + n_b - 2
    sp2 = ((n_a - 1) * s_a ** 2 + (n_b - 1) * s_b ** 2) / df2
    sp = np.sqrt(sp2)
    t_obs = (mean_a - mean_b) / np.sqrt(sp2 * (1.0 / n_a + 1.0 / n_b))
    t_crit = stats.t.ppf(0.975, df=df2)
    p_val2 = 2.0 * (1.0 - stats.t.cdf(abs(t_obs), df=df2))
    cohen_d = (mean_a - mean_b) / sp
    print(f"df={df2} | Sp^2={sp2:.4f} | t_obs={t_obs:.4f} | t_crit={t_crit:.4f} | p-value={p_val2:.6e} | d={cohen_d:.4f}")

    print("\n=== БЛОК 2 (Частина 2: Парна кореляція та регресія) ===")
    n_reg = 60
    X_size = np.linspace(10, 150, n_reg)
    Y_time = 1.8 + 0.14 * X_size + np.random.normal(0, 1.8, n_reg)
    r_pear, p_pear = stats.pearsonr(X_size, Y_time)
    slope, intercept, r_val, _, _ = stats.linregress(X_size, Y_time)
    R2_b2 = r_val ** 2
    print(f"y_hat = {intercept:.4f} + {slope:.4f} * X | r={r_pear:.4f} | R^2={R2_b2:.4f} | p-value={p_pear:.4e}")

    if HAS_PLOT:
        fig, ax = plt.subplots(figsize=(8.8, 4.8))
        ax.scatter(X_size, Y_time, color='#4C72B0', alpha=0.75, s=32, label='Спостереження (n = 60)')
        ax.plot(X_size, intercept + slope * X_size, color='#C44E52', linewidth=2.2,
                label=f'Регресія: $\\hat{{y}} = {intercept:.2f} + {slope:.4f}x$\n$r = {r_pear:.4f},\\; R^2 = {R2_b2:.4f}$')
        ax.set_title('Блок 2 (Варіант 2). Залежність часу сортування від розміру масиву')
        ax.set_xlabel('Розмір масиву X, тис. елементів')
        ax.set_ylabel('Час виконання Y, мс')
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.savefig('block2_regression.png', dpi=150)
        plt.close(fig)

    print("\n=== БЛОК 3: Множинна регресія та ANOVA (n=100) ===")
    n3 = 100
    X1 = np.random.uniform(20, 90, n3)
    X2 = np.random.uniform(5, 50, n3)
    eps3 = np.random.normal(0, 4.0, n3)
    Y3 = 10.0 + 0.5 * X1 + 1.2 * X2 + eps3

    X_design = np.column_stack((np.ones(n3), X1, X2))
    if HAS_SM:
        model = sm.OLS(Y3, X_design).fit()
        b0, b1, b2 = model.params
        Y3_hat = model.fittedvalues
        residuals = model.resid
        R2_3 = model.rsquared
        R2_adj3 = model.rsquared_adj
        F_stat = model.fvalue
        F_pval = model.f_pvalue
    else:
        params, _, _, _ = np.linalg.lstsq(X_design, Y3, rcond=None)
        b0, b1, b2 = params
        Y3_hat = X_design @ params
        residuals = Y3 - Y3_hat
        SSR = np.sum((Y3_hat - np.mean(Y3)) ** 2)
        SSE = np.sum(residuals ** 2)
        SST = SSR + SSE
        R2_3 = SSR / SST
        R2_adj3 = 1.0 - (1.0 - R2_3) * (n3 - 1) / (n3 - 3)
        F_stat = (SSR / 2) / (SSE / (n3 - 3))
        F_pval = 1.0 - stats.f.cdf(F_stat, 2, n3 - 3)

    SSR = np.sum((Y3_hat - np.mean(Y3)) ** 2)
    SSE = np.sum(residuals ** 2)
    print(f"b0={b0:.4f} | b1={b1:.4f} | b2={b2:.4f}")
    print(f"R^2={R2_3:.4f} | R^2_adj={R2_adj3:.4f} | SSR={SSR:.2f} | SSE={SSE:.2f}")
    print(f"F={F_stat:.2f} | p-value={F_pval:.4e} | resid_std={np.std(residuals, ddof=1):.4f}")

    if HAS_PLOT:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
        ax1.scatter(Y3, Y3_hat, color='#4C72B0', alpha=0.75, s=30, label='Точки $(y_i, \\hat{y}_i)$')
        lims = [min(Y3.min(), Y3_hat.min()) - 3, max(Y3.max(), Y3_hat.max()) + 3]
        ax1.plot(lims, lims, 'r--', linewidth=1.8, label='Ідеальний прогноз $y = \\hat{y}$')
        ax1.set_title(f'Фактичні Y vs прогнозовані $\\hat{{Y}}$ ($R^2 = {R2_3:.4f}$)')
        ax1.set_xlabel('Фактичний час відгуку Y, мс')
        ax1.set_ylabel('Прогнозований час $\\hat{Y}$, мс')
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2.scatter(Y3_hat, residuals, color='#55A868', alpha=0.75, s=30, label='Залишки $e_i = y_i - \\hat{y}_i$')
        ax2.axhline(0, color='red', linestyle='--', linewidth=1.8, label='Нульова лінія')
        ax2.set_title('Графік залишків $e_i$ від прогнозу $\\hat{Y}$')
        ax2.set_xlabel('Прогнозований час $\\hat{Y}$, мс')
        ax2.set_ylabel('Залишки $e_i$, мс')
        ax2.grid(True, alpha=0.3)
        ax2.legend()

        fig.suptitle('Блок 3. Множинна регресія часу відгуку від CPU та запитів БД (n = 100)')
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.savefig('block3_mlr_residuals.png', dpi=150)
        plt.close(fig)

    print("\n=== БЛОК 4 (Варіант 5: Затримки мережі, chi2, n=150) ===")
    n4 = 150
    X4 = np.random.normal(loc=45.0, scale=8.0, size=n4)
    x_bar4 = np.mean(X4)
    S4 = np.std(X4, ddof=1)
    cutoffs = np.array([-np.inf, 33.0, 39.0, 45.0, 51.0, 57.0, np.inf])
    O4, _ = np.histogram(X4, bins=cutoffs)
    z4 = (cutoffs - x_bar4) / S4
    p4 = stats.norm.cdf(z4[1:]) - stats.norm.cdf(z4[:-1])
    E4 = n4 * p4
    chi2_obs4 = np.sum((O4 - E4) ** 2 / E4)
    df4 = len(O4) - 1 - 2
    chi2_crit4 = stats.chi2.ppf(0.95, df=df4)
    pval4 = 1.0 - stats.chi2.cdf(chi2_obs4, df=df4)
    print(f"x_bar={x_bar4:.2f} | S={S4:.2f} | df={df4} | chi2_obs={chi2_obs4:.4f} | chi2_crit={chi2_crit4:.4f} | p-value={pval4:.4f}")

    if HAS_PLOT:
        fig, ax = plt.subplots(figsize=(8.8, 4.8))
        plot_bins = [21, 27, 33, 39, 45, 51, 57, 63, 69]
        x_grid4 = np.linspace(20, 70, 300)
        ax.hist(X4, bins=plot_bins, density=True, alpha=0.65, color='#4C72B0', edgecolor='white', label='Емпірична щільність (n = 150)')
        ax.plot(x_grid4, stats.norm.pdf(x_grid4, loc=x_bar4, scale=S4), 'r-', linewidth=2.2,
                label=f'Теоретична $N({x_bar4:.2f}, {S4:.2f}^2)$')
        ax.set_title(f'Блок 4 (Варіант 5). Перевірка нормальності затримок мережі ($\\chi^2 = {chi2_obs4:.2f},\\; p = {pval4:.3f}$)')
        ax.set_xlabel('Затримка мережі, мс')
        ax.set_ylabel('Щільність ймовірності')
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.savefig('block4_network_chi2.png', dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
