from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate
#import gradio as gr
import os
from enum import Enum
import httpx
from langchain_google_genai.chat_models import (
    ChatGoogleGenerativeAIError,
    GoogleAPIError,
    GoogleRateLimitError,
)
from pydantic import BaseModel, Field, ValidationError
from typing import Optional
from datetime import datetime
import time
import logging
from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# Model interface
model = init_chat_model(model="google_genai:gemini-3.6-flash", api_key=os.getenv("GOOGLE_API_KEY"), timeout=50, max_retries=0)

#Prompt template
prompt_template_str = """
You are an expert nutritional analyst. Analyze the following food item or meal input:

[INPUT DATA]
{input_text}

[ANALYSIS INSTRUCTIONS]
1. Component Breakdown: Deconstruct the input into its individual food items (e.g., separate a cooked meal into its main component ingredients).
2. Portion Determination:
   - If explicit nutritional data or weight is provided in the input, prioritize those exact figures.
   - If a cooked dish is listed (e.g., "lentils with rice"), assume a standard single-person serving size.
   - If a single whole item is listed (e.g., "one apple"), calculate for one whole medium unit.
   - For all other cases, rely on standard nutritional databases (such as USDA) to estimate values.
3. Extracted Attributes:
   - Calories (kcal)
   - Proteins (g)
   - Carbohydrates (g)
   - Fats (g)
   - suggested_portion 

Formatting guidance:
- "Alimento": Component name, including estimated portion weight in parentheses (e.g., "Lentils (150g)").
- "Calories", "Proteins", "Carbohydrates", "Fats": Value followed by unit ("kcal" or "g").
"""


#Model Input
class MealCategory(str, Enum):
    BREAKFAST = "Breakfast"
    LUNCH = "Lunch" 
    DINNER = "Dinner"
    SNACK = "Snack"

class Meal(BaseModel):
  category: MealCategory
  food: str = Field(description="Food introduced by the user")#In a future I would like it to be a picture
  time_registry:datetime = Field(description="Timestamp of the meal in ISO 8601 format")

#Model Output
class MealComponents(BaseModel):
  food: str = Field(description="Name of the food item or meal component")
  calories: float = Field(description="Calories in kcal")
  proteins: float = Field(description="Proteins in grams")
  carbohydrates: float = Field(description="Carbohydrates in grams")
  fats: float = Field(description="Fats in grams")
  suggested_portion: Optional[str] = Field(description="Suggested portion size if applicable")

class MealAnalisis(BaseModel):
  meal_components: list[MealComponents]


#Input validation function
def validate_meal(data):
  return Meal.model_validate(data)

def get_response(prompt_template_str, input_text):
    prompt_template = PromptTemplate.from_template(prompt_template_str)
    prompt = prompt_template.format(input_text=input_text)
    structured_response = model.with_structured_output(MealAnalisis)
    # Call the model with the prompt
    response = structured_response.invoke(prompt)
    return response

def handle_error(attempt, e):
  if attempt < 3:
    time.sleep(2**attempt)
  logging.warning(f"{e}: attempt {attempt} of 3")
          
def MealDetails(data):
  try:
    validated = validate_meal(data)
  except ValidationError as e:
    logging.error(e)
    return print("Invalid input data. Please check the format and try again.")

  for attempt in range(1,4):
    try:
      return get_response(prompt_template_str, validated.food)
    except (
      GoogleRateLimitError,
      GoogleAPIError,
      httpx.TimeoutException,
      httpx.NetworkError,
    ) as e:
      handle_error(attempt, e)
    except ChatGoogleGenerativeAIError as e :
      handle_error(attempt, e)
  return print("The service is not responding. Please try again later.")
  


if __name__ == "__main__":

    data = {
    "category": "Breakfast",
    "food": "arroz blanco con lentejas y ensalda de tomate y pepino",
    "time_registry": "2026-11-25T12:30:00Z"
    }
    print(MealDetails(data))
