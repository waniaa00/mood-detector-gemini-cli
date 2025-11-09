from transformers import pipeline

def analyze_sentiment(text):
    """
    Analyzes the sentiment of the given text and determines if it conveys happiness, sadness, or anger.
    """
    # Using a pre-trained sentiment analysis model
    # You might need to install 'torch' or 'tensorflow' as well, depending on the backend
    # For this example, we'll assume a general sentiment analysis model that can categorize emotions.
    # A more specific model might be needed for fine-grained emotion detection.
    
    # For demonstration, let's use a general sentiment pipeline and map its output to our desired emotions.
    # In a real-world scenario, you'd fine-tune a model or use one specifically trained for these emotions.
    
    classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    result = classifier(text)
    
    # The model above typically outputs POSITIVE/NEGATIVE. We need to map this to happiness/sadness/anger.
    # This is a simplification. For accurate emotion detection, a model trained on emotion datasets is required.
    
    label = result[0]['label']
    score = result[0]['score']

    if label == 'POSITIVE' and score > 0.9:
        return "Happiness"
    elif label == 'NEGATIVE' and score > 0.8: # Strong negative
        return "Sadness" # Could also be anger, needs more sophisticated model
    elif label == 'NEGATIVE' and score <= 0.8 and score > 0.5: # Moderate negative
        return "Anger" # A very rough heuristic
    else:
        return "Neutral or Undetermined"

if __name__ == "__main__":
    sentence = input("Enter a sentence to analyze its mood: ")
    emotion = analyze_sentiment(sentence)
    print(f"The sentence conveys: {emotion}")