import pandas as pd
import numpy as np

class RiskAnalyzer:

    def __init__(self):

        self.weights = {
            'unemployment': 0.40,
            'covid': 0.30,
            'labour': 0.15,
            'volatility': 0.15
        }

    def normalize(self, col):

        min_v = col.min()
        max_v = col.max()

        if max_v == min_v:
            return pd.Series(50, index=col.index)

        return 100 * (col - min_v) / (max_v - min_v)

    def calculate_risk_score(self, df):

        data = df.copy()

        base = data.groupby('Region').agg({
            'Unemployment_Rate': ['mean', 'std'],
            'Labour_Participation_Rate': 'mean'
        })

        base.columns = ['Unemp_Mean', 'Volatility', 'LPR']

        base['Volatility'] = base['Volatility'].fillna(0)

        pre = data[data['Covid_Period'] == 'Pre-COVID'].groupby('Region')['Unemployment_Rate'].mean()
        post = data[data['Covid_Period'] == 'Post-COVID'].groupby('Region')['Unemployment_Rate'].mean()

        base['COVID_Impact'] = (post - pre).fillna(0)

        base['Unemp_Norm'] = self.normalize(base['Unemp_Mean'])
        base['COVID_Norm'] = self.normalize(base['COVID_Impact'])
        base['Vol_Norm'] = self.normalize(base['Volatility'])

        lpr = base['LPR']
        base['LPR_Norm'] = 100 * (lpr.max() - lpr) / (lpr.max() - lpr.min() + 1e-9)

        base['Risk_Score'] = (
            self.weights['unemployment'] * base['Unemp_Norm'] +
            self.weights['covid'] * base['COVID_Norm'] +
            self.weights['labour'] * base['LPR_Norm'] +
            self.weights['volatility'] * base['Vol_Norm']
        )

        base['Risk_Category'] = pd.cut(
            base['Risk_Score'],
            bins=[0, 30, 50, 70, 100],
            labels=['Low', 'Medium', 'High', 'Critical']
        )

        return base.sort_values('Risk_Score', ascending=False)