class PolicyRecommendationEngine:

    def __init__(self, df, risk_data, clusters):
        self.df = df
        self.risk = risk_data
        self.clusters = clusters

    # =========================
    # EMERGENCY ACTIONS
    # =========================
    def emergency_actions(self):

        critical = self.risk[
            self.risk['Risk_Category'] == 'Critical'
        ]

        if critical.empty:
            return {"message": "No critical states found"}

        return {
            "states": critical.index.tolist(),
            "actions": [
                "Emergency job creation programs",
                "Direct cash support",
                "Food security assistance",
                "Skill training programs"
            ]
        }

    # =========================
    # CLUSTER BASED ACTIONS
    # =========================
    def cluster_actions(self):

        output = {}

        for name in self.clusters['Cluster_Name'].unique():

            states = self.clusters[
                self.clusters['Cluster_Name'] == name
            ].index.tolist()

            if "High" in name:
                action = "Emergency intervention"
                priority = "HIGH"
            elif "Medium" in name:
                action = "Targeted support"
                priority = "MEDIUM"
            else:
                action = "Preventive monitoring"
                priority = "LOW"

            output[name] = {
                "states": states,
                "action": action,
                "priority": priority
            }

        return output

    # =========================
    # EXECUTIVE SUMMARY
    # =========================
    def generate_executive_summary(self):

        pre = self.df[
            self.df['Covid_Period'] == 'Pre-COVID'
        ]['Unemployment_Rate'].mean()

        post = self.df[
            self.df['Covid_Period'] == 'Post-COVID'
        ]['Unemployment_Rate'].mean()

        critical_count = len(
            self.risk[
                self.risk['Risk_Category'] == 'Critical'
            ]
        )

        return {
            "avg_unemployment": round(self.df['Unemployment_Rate'].mean(), 2),
            "covid_impact": round(post - pre, 2),
            "critical_states": int(critical_count),
            "message": [
                "Focus on high risk regions",
                "Expand employment programs",
                "Strengthen recovery policies"
            ]
        }