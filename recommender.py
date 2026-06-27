import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class RecommendationSystem:

    def __init__(self, dataset):

        self.data = pd.read_csv(dataset)

        self.vectorizer = TfidfVectorizer()

        self.skill_vectors = self.vectorizer.fit_transform(self.data["Skills"])

    def recommend(self, user_skills, top_n=3):

        # Convert user input into TF-IDF vector
        user_vector = self.vectorizer.transform([user_skills])

        # Calculate cosine similarity
        similarity = cosine_similarity(user_vector, self.skill_vectors).flatten()

        # Convert user skills into a set
        user_skill_set = set(skill.strip().lower() for skill in user_skills.split(","))

        recommendations = []

        for index, row in self.data.iterrows():

            # Convert role skills into a set
            role_skill_set = set(skill.strip().lower() for skill in row["Skills"].split(","))

            # Find matched and missing skills
            matched = user_skill_set.intersection(role_skill_set)
            missing = role_skill_set.difference(user_skill_set)

            # Calculate skill match percentage
            skill_match = len(matched) / len(role_skill_set)

            # Final score (70% AI similarity + 30% skill match)
            final_score = (0.7 * similarity[index]) + (0.3 * skill_match)

            recommendations.append({
                "Role": row["Role"],
                "Skills": row["Skills"],
                "Match": final_score,
                "Matched": ", ".join(matched),
                "Missing": ", ".join(missing)
            })

        recommendations = pd.DataFrame(recommendations)

        recommendations = recommendations.sort_values(
            by="Match",
            ascending=False
        )

        return recommendations.head(top_n)