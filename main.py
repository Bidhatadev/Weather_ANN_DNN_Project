def main():
    print("WEATHER PREDICTION USING ANN AND DNN")
    print("1. Train ANN and DNN")
    print("2. Evaluate both models")
    print("3. Predict using both models")
    choice = input("Choose 1, 2, or 3: ").strip()

    if choice == "1":
        from src.train import main as run
        run()
    elif choice == "2":
        from src.evaluate import main as run
        run()
    elif choice == "3":
        from src.predict import main as run
        run()
    else:
        print("Invalid choice.")

if __name__ == "__main__":
    main()
