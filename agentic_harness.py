from pathlib import Path
import chainlit as cl
import sqlite3

from appConstants import WORK_TYPE
from tools.identify_work import identify_work_type
from tools.model_router import get_model_for_category
from tools.pii_agent import pii_identification_agent

path= "harness.db"
DB_PATH = Path(path)

def get_credits(user_id: str) -> int:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row  
        row = conn.execute(
            "SELECT ai_credit FROM user_ai_credits WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        return row["ai_credit"] if row else 0

@cl.on_message
async def agentic_harness(message: cl.Message):
    """
    This function is the main entry point for the Agentic Harness. It takes in a model, a repository path, and a requirement string as input.
      It then runs the model on the repository and checks for SONAR issues. Finally, it returns a report of the issues found and suggestions for fixing them.
    """

    user_prompt = message.content
    user_id = "hello_user_1"
    credits = get_credits(user_id)
    """Checking if the user has sufficient credits to run the Agentic Harness. 
    If not, it sends a message to the user indicating that they need to purchase more credits."""
    if credits <= 0:
        await cl.Message(
            content="You have insufficient credits to run the Agentic Harness. Please purchase more credits to continue.",
            author="Agentic Harness",
        ).send()
        return

    
    """Check PII"""
    async with cl.Step(
        name="Checking for Personally Identifiable Information (PII) in the user prompt",
        type="tool",
    ) as step:
      is_pii_detected, redacted_prompt = await cl.make_async(pii_identification_agent)(
          user_prompt,
          get_model_for_category("pii_identification"),
      )
      if is_pii_detected:
          step.output = (
                f"⚠️ **Wait — PII was detected in your message and has been redacted before continuing:**\n\n"
                f"> `{redacted_prompt}`"
            )
          user_prompt = redacted_prompt
      else:
          step.output= "✅ No PII detected in the user prompt. Proceeding with the Agentic Harness execution."


    
    """Read prompt and validate the task is code review find the task based on WORK_TYPE category."""
    async with cl.Step(
            name="Identifying the type of work to be performed",
            type="tool",
        ) as step:
      work_type = await cl.make_async(identify_work_type)(
          user_prompt,
          get_model_for_category("quick_classification")
      )
      step.output = f"Identified work type: {work_type.name}"

    if(work_type ==WORK_TYPE.OTHER):
        await cl.Message(
            content="The identified work type is 'OTHER', which is not supported by the Agentic Harness. Please provide a relevant request.",
            author="Agentic Harness",
        ).send()
        return

    """Estimate credits required for the task based on the work type. If the user has sufficient credits, proceed with the task execution."""
    
    """Based on type of WORK TYPE, the prompt should have few property like workspace path, requirement string get them validate the folder path. 
    The file types in the folder the language used based on which tools needs to be filtered and the model to be used for the task execution."""

    print("Running the Agentic Harness...", redacted_prompt)

    
    