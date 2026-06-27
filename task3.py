from recommender import RecommendationSystem


def main():

    print("=" * 60)
    print(" PROJECT LEAN - AI RECOMMENDATION ENGINE")
    print("=" * 60)

    print("\nEnter at least 5 skills.")
    print("Example: Python SQL Machine Learning\n")

    skills = input("Enter your skills: ")

    if skills.strip() == "":
        print("Please enter your skills.")
        return

    print("\nFinding best matches...")
    print()

    system = RecommendationSystem("dataset.csv")

    recommendations = system.recommend(skills)

    print("=" * 60)
    print("TOP RECOMMENDED ENGINEERING ROLES")
    print("=" * 60)

    for i, (_, row) in enumerate(recommendations.iterrows(), start=1):

        print(f"\n{i}. {row['Role']}")
        print(f"Match Score : {row['Match']*100:.2f}%")
        print(f"Required Skills : {row['Skills']}")

    print("\nRecommendation completed successfully.")


if __name__ == "__main__":
    main()