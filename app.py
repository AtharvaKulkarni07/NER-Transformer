from transformers import pipeline
import gradio as gr

# Load NER pipeline
ner_pipeline = pipeline(
    "ner",
    model="elastic/distilbert-base-cased-finetuned-conll03-english",
    aggregation_strategy="simple"
)

# Function
def detect_entities(text):

    if not text.strip():
        return "Please enter some text."

    results = ner_pipeline(text)

    if not results:
        return "No entities detected."

    output = ""

    for entity in results:

        entity_name = entity["word"]
        entity_type = entity["entity_group"]
        confidence = round(entity["score"], 2)

        # Convert short labels to readable names
        label_map = {
            "PER": "Person",
            "ORG": "Organization",
            "LOC": "Location",
            "MISC": "Miscellaneous"
        }

        readable_label = label_map.get(entity_type, entity_type)

        output += (
            f"Entity Name : {entity_name}\n"
            f"Entity Type : {readable_label}\n"
            f"Confidence  : {confidence}\n"
            f"{'='*40}\n"
        )

    return output


# Gradio Interface
interface = gr.Interface(
    fn=detect_entities,

    inputs=gr.Textbox(
        lines=10,
        placeholder="Enter text here...",
        label="Input Text"
    ),

    outputs=gr.Textbox(
        lines=15,
        label="Detected Entities"
    ),

    title="Named Entity Recognition (NER)",

    description="""
    Detect people, organizations, locations, and other named entities using Hugging Face Transformers.
    """
)

# Launch app
interface.launch()