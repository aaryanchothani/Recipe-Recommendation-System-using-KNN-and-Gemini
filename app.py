import streamlit as st
import pandas as pd
import joblib
from googletrans import Translator
import os
import google.generativeai as genai
import json  
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Recipe Recommendation System", layout="centered")

translator = Translator()

@st.cache_resource
def load_knn_model():
    return joblib.load('model/knn_model_1.pkl') 

@st.cache_resource
def load_vectorizer():
    return joblib.load('tfidf_vectorizer_1.pkl') 

@st.cache_data
def load_recipes():
    df = pd.read_csv('Final_Dataset.csv')
    return df.dropna()

knn_model = load_knn_model()
vectorizer = load_vectorizer()
df = load_recipes()
API_KEY = os.getenv("API_KEY")

def recommend_recipes(input_features):
    input_ingredients = ' '.join(input_features).strip()
    input_vector = vectorizer.transform([input_ingredients])
    distances, indices = knn_model.kneighbors(input_vector)
    recommendations = df.iloc[indices[0]]
    return recommendations

def translate_hinglish_to_english(ingredients_list):
    translated_ingredients = []
    for ingredient in ingredients_list:
        translation = translator.translate(ingredient, src='auto', dest='en')
        translated_ingredients.append(translation.text.capitalize())
    return translated_ingredients

import re

def parse_gemini_response(raw_response):
    name_match = re.search(r'\*\*Recipe Name:\*\*(.*?)\*\*Ingredients:\*\*', raw_response, re.DOTALL)
    ingredients_match = re.search(r'\*\*Ingredients:\*\*(.*?)\*\*Steps:\*\*', raw_response, re.DOTALL)
    steps_match = re.search(r'\*\*Steps:\*\*(.*?)\*\*Time:\*\*', raw_response, re.DOTALL)
    time_match = re.search(r'\*\*Time:\*\*(.*?)\*\*Tags:\*\*', raw_response, re.DOTALL)
    tags_match = re.search(r'\*\*Tags:\*\*(.*)', raw_response, re.DOTALL)

    name = " "
    if name_match:
        name = name_match.group(1).strip()

    ingredients = []
    if ingredients_match:
        ingredients = [ingredient.strip().strip('-') for ingredient in ingredients_match.group(1).strip().split('\n') if ingredient]

    steps = []
    if steps_match:
        steps = [step.strip().strip('1. ').strip('2. ').strip('3. ').strip('4. ').strip('5. ') for step in steps_match.group(1).strip().split('\n') if step]

    time_info = {}
    if time_match:
        time_info_list = [line.strip() for line in time_match.group(1).strip().split('\n') if line]
        for time_line in time_info_list:
            if 'Preparation:' in time_line:
                time_info['Preparation'] = time_line.replace('Preparation:', '').strip()
            elif 'Cooking:' in time_line:
                time_info['Cooking'] = time_line.replace('Cooking:', '').strip()
            elif 'Total:' in time_line:
                time_info['Total'] = time_line.replace('Total:', '').strip()

    tags = []
    if tags_match:
        tags = [tag.strip().strip('-') for tag in tags_match.group(1).strip().split('\n') if tag]

    return {
        'ai_recipe_name': name,
        'ingredients': ingredients,
        'steps': steps,
        'time': time_info,
        'tags': tags
    }

def generate_recipe_with_gemini(ingredients):
    genai.configure(api_key=API_KEY)

    generation_config = {
        "temperature": 0.9,
        "top_p": 1,
        "max_output_tokens": 2048,
        "response_mime_type": "text/plain",
    }

    model = genai.GenerativeModel(
        model_name="gemini-1.0-pro",
        generation_config=generation_config,
    )

    chat_session = model.start_chat(
        history=[]
    )

    response = chat_session.send_message(f"Suggest a recipe using ingredients: {', '.join(ingredients)}. Return the Recipe Name, Ingredients, steps, time, and tags of the recipe.")
    
    print("Raw Gemini API Response:", response.text)

    gemini_data = parse_gemini_response(response.text)

    return gemini_data


st.markdown(
    """
    <style>
        .title {
            color: #ffffff; 
            font-size: 36px;
            text-align: center;
            margin-bottom: 20px;
        }
        .subheader {
            color: #f8f9fa; 
            font-size: 20px;
            text-align: center;
            margin-bottom: 10px;
        }
        .recipe-card {
            background-color: #212529;
            border-radius: 10px;
            padding: 20px;
            margin: 10px 0;
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
            transition: transform 0.2s ease-in-out;
        }
        .recipe-card:hover {
            transform: scale(1.05);
            box-shadow: 0 8px 16px rgba(0, 0, 0, 0.4);
        }
        h2 {
            color: #f8f9fa;
        }
        h4 {
            color: #f8f9fa;
            border-bottom: 2px solid #f8f9fa;
            padding-bottom: 5px;
        }
        ul {
            padding-left: 20px;
        }
        li {
            color: #e9ecef;
        }
        p {
            color: #e9ecef;
        }
        .tags {
            display: inline-block;
            background-color: #007bff;
            color: white;
            border-radius: 5px;
            padding: 5px 10px;
            margin: 5px;
            font-size: 14px;
        }
        h5 {
            color: #535353;
        }
        .ai-rec {
            background-color: #3f391696;
            border: 1px solid #86782fa1;
        }
    </style>
    """, 
    unsafe_allow_html=True
)

st.title("🍽️ Recipe Recommendation System")
st.write("🥗 Enter the ingredients you have (Hinglish or English):")

input_ingredients = st.text_input("🧑‍🍳 Ingredients (comma-separated):")

if st.button("Get Recommendations 🍴"):
    if input_ingredients:
        input_features = [ingredient.strip() for ingredient in input_ingredients.split(',')]
        translated_features = translate_hinglish_to_english(input_features)
        
        recommendations = recommend_recipes(translated_features)
        
        gemini_recipe = generate_recipe_with_gemini(translated_features)


        if gemini_recipe:
            st.write("### Recommended Recipes 🌟")
            ai_recipe_name = gemini_recipe['ai_recipe_name']
            ai_ingredients = gemini_recipe['ingredients']
            ai_steps = gemini_recipe['steps']
            ai_time = gemini_recipe['time']  
            ai_tags = gemini_recipe['tags']

            st.markdown(
                f"""
                <div class="recipe-card ai-rec">
                    <h2>🍴 {ai_recipe_name}</h2>
                    <h5>AI-Generated Recipe. <h5>
                    <h4>Ingredients:</h4>
                    <ul>
                        {''.join([f"<li>{ingredient.strip().capitalize()}</li>" for ingredient in ai_ingredients])}
                    </ul>
                    <h4>Steps:</h4>
                    <ul>
                        {''.join([f"<li>{step.strip().capitalize()}</li>" for step in ai_steps])}
                    </ul>
                    <h4>Time:</h4>
                    <p>⏱️ Preparation: {ai_time.get('Preparation', 'N/A')} </p>
                    <p>⏱️ Cooking: {ai_time.get('Cooking', 'N/A')} minutes</p>
                    <p>⏱️ Total: {ai_time.get('Total', 'N/A')} </p>
                    <h4>Tags:</h4>
                    <div>{''.join([f'<span class="tags">{tag.strip().capitalize()}</span>' for tag in ai_tags if tag.strip()])}</div>
                </div>
                """,
                unsafe_allow_html=True
            )



        if not recommendations.empty:
            for index, row in recommendations.iterrows():
                ingredients_list = "".join([f"<li>{ingredient.strip().capitalize()}</li>" for ingredient in row['ingredients'].strip("[]").replace("'", "").split(',')])
                steps_list = "".join([f"<li>{step.strip().capitalize()}</li>" for step in row['steps'].strip("[]").replace("'", "").split(',')])
                
                recipe_id = row['id']
                food_com_link = f"https://www.food.com/recipe/{row['name'].replace(' ', '-').lower()}-{row['id']}"
                description = row['description']
                
                tags = row['tags'].strip("[]").replace("'", "").split(',')
                formatted_tags = "".join([f'<span class="tags">{tag.strip().capitalize()}</span>' for tag in tags if tag.strip()])

                st.markdown(
                    f"""
                    <div class="recipe-card">
                        <h2>🍴 <a href="{food_com_link}" target="_blank">{row['name'].capitalize()}</a></h2>
                        <p>{description}</p>
                        <h4>Ingredients:</h4>
                        <ul>
                            {ingredients_list}
                        </ul>
                        <h4>Steps:</h4>
                        <ul>
                            {steps_list}
                        </ul>
                        <h4>Time:</h4>
                        <p>⏱️ {row['minutes']} minutes</p>
                        <h4>Tags:</h4>
                        <div>{formatted_tags}</div>
                    </div>
                    """, 
                    unsafe_allow_html=True
                )

       