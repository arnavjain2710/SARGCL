import os
import argparse
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
import random


# def vlm(text, img_path, unique_labels):
#     # Dummy implementation for illustration purposes
#     # Replace this with actual VLM inference code
#     return random.choice(unique_labels)

def vlm(text, img_path, unique_labels):
    prompt = f"""You are a helpful assistant that classifies the disaster-related content of social media posts containing both text and images. Given the text and the image, classify the post into one of the following categories: {unique_labels}.
    You should consider both the textual and visual information to make an accurate classification.
    You should return your answer into the <label> tag only. Do not include any other text or explanation in your response.
    Your reasoning behing your answer should be in <reasoning> tag only. Do not include any other text or explanation in your response."""
    answer = f"<label>{random.choice(unique_labels)}</label><reasoning>This is a placeholder reasoning.</reasoning>"
    return answer.split("<label>")[1].split("</label>")[0].strip()

def evaluate_vlm(test_csv, output_dir, csv_file_name ,image_base_path="CrisisMMD_v2.0"):
    # Load test set
    print(f"Loading test CSV: {test_csv}")
    df_test = pd.read_csv(test_csv, sep="\t")

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Collect ground truth labels
    y_true = df_test["label"].tolist()
    unique_labels = sorted(list(set(y_true)))
    print(f"Unique labels in test set: {unique_labels}")

    # Predictions storage
    y_pred = []
    all_results = []

    print("\nRunning VLM inference on test set...")
    for idx, row in df_test.iterrows():
        text = row["tweet_text"]
        relative_img_path = row["image"]
        if relative_img_path.startswith("/"):
            relative_img_path = relative_img_path[1:]
        img_path = os.path.join(image_base_path, relative_img_path)

        gt_label = row["label"]

        try:
            pred_label = vlm(text, img_path, unique_labels)  # Call VLM for prediction
        except Exception as e:
            print(f"Error processing idx {idx}: {e}")
            pred_label = None

        y_pred.append(pred_label)
        all_results.append({
            "image_path": img_path,
            "text": text,
            "true_label": gt_label,
            "predicted_label": pred_label
        })

    # Save predictions
    results_df = pd.DataFrame(all_results)
    output_path = os.path.join(output_dir, csv_file_name)
    results_df.to_csv(output_path, index=False)
    print(f"\nPredictions saved to: {output_path}")

    # Compute metrics
    print("\n--- Evaluation Metrics ---")
    valid_idx = [i for i, p in enumerate(y_pred) if p is not None]
    y_true_valid = [y_true[i] for i in valid_idx]
    y_pred_valid = [y_pred[i] for i in valid_idx]

    acc = accuracy_score(y_true_valid, y_pred_valid)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_valid, y_pred_valid, average="weighted", zero_division=0
    )
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_true_valid, y_pred_valid, labels=unique_labels, zero_division=0))

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate VLM on disaster dataset test set")
    parser.add_argument("--test_csv", type=str, default = "crisismmd_datasplit_agreed_label/task_informative_text_img_agreed_lab_test.tsv", help="Path to test CSV file")
    parser.add_argument("--output_dir", type=str, default="VLMS", help="Directory to save predictions")
    parser.add_argument("--image_base_path", type=str, default="CrisisMMD_v2.0", help="Base path for images")
    parser.add_argument("--csv_file_name", type=str, default="random.csv", help="Name of the output CSV file")
    args = parser.parse_args()

    evaluate_vlm(args.test_csv, args.output_dir, args.csv_file_name , args.image_base_path)
