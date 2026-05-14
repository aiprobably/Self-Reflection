#libraries
import json
import os
from datetime import datetime
import PyPDF2
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM

load_dotenv() #.env has keys all keys load in program

MAX_MEMORY_ENTRIES = 20

class DocumentProcessor:
    def __init__(self):
        self.memory_file = "memory.json"
        self.memory = self.load_memory() #this is custom
        self.llm = LLM(
            model = f"bedrock/{os.getenv('AWS_MODEL_ID')}",
            temperature = 0.1,
            max_tokens = 2000
        )

        #create agents  - custom
        self.extraction_agent = self.create_extraction_agent()
        self.validation_agent = self.create_validation_agent()
        self.reflection_agent = self.create_reflection_agent()

    def load_memory(self):
        if os.path.exists(self.memory_file):
            with open(self.memory_file, "r") as f:
                return json.load(f).get("learnings",[])
        return []

    def save_memory(self):
        with open(self.memory_file, "w") as f:
            json.dump({"learnings": self.memory}, f, indent=2)

    def extract_text_from_pdf(self,pdf_path):
        with open(pdf_path, "rb") as file:
            reader = PyPDF2.PdfReader(file)
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
        return text

    def format_memory_for_context(self):
        if not self.memory:
            return "No previous learnings"

        memory_text = "LEARNED PATTERNS:\n"
        for learning in self.memory[-3:]:
            memory_text += f"- {learning['correction']}\n"
        return memory_text

    def create_extraction_agent(self):
        return Agent(
            role="Paystub Data Extractor",
            goal = "Extract structured data from paystub documents with high accuracy",
            backstory = "Expert at reading paystubs and learning from mistakes",
            llm= self.llm,
            verbose = True
        )

    def create_validation_agent(self):
        return Agent(
            role="Paystub Data Validator",
            goal = "Validate extracted data for possible errors",
            backstory = "Meticulous validator who catches inconsistencies",
            llm= self.llm,
            verbose = True
        )

    def create_reflection_agent(self):
        return Agent(
            role="Paystub Learning Analyst",
            goal = "Analyze mistakes and create learning rules",
            backstory = "Self-reflection expert who learns from errors",
            llm= self.llm,
            verbose = True
        )

    def create_extraction_task(self, document_text):
        memory_context = self.format_memory_for_context()
        return Task(
            description = f"""Extract paystub data from this document:
{memory_context}

Document:{document_text}

Return ONLY valid JSON:
{{
    "employee_name":"string",
    "pay_period_start":"YYYY-MM-DD",
    "pay_period_end":"YYYY-MM-DD",
    "pay_date":"YYYY-MM-DD",
    "gross_pay":"number",
    "net_pay":"number",
    "total_deductions":"number",
    "ytd_gross":"number",
    "confidence":"0.0-1.0"
}}

Look for explicit labels like 'Pay Date', 'Gross Pay', 'Net Pay'.""",
            agent = self.extraction_agent,
            expected_output = "Valid JSON with paystub data",
        )


    def create_validation_task(self, extraction_result):
        return Task(
            description = f"""Validate this paystub data:
{extraction_result}

Check for:
1. pay_period_start <= pay_period_end
2. pay_date >= pay_period_end
3. gross_pay >= net_pay
4. gross_pay = net_pay + total_deductions
5. confidence >= 0.70

Return JSON (use lowercase true/false):
{{
    "is_valid": true,
    "errors": [{{"field": "name", "message": "error"}}]
}}""",
            agent = self.validation_agent,
            expected_output = "JSON validation report"
        )

    def create_reflection_task(self, document_text, extraction, errors):
        return Task(
            description = f"""Analyze paystub extraction mistakes:
Document : {document_text}
Extraction : {extraction}
Errors : {errors}

Return JSON:
{{
    "mistake_description":"what went wrong",
    "correction_rule":"rule to prevent this",
    "confidence" : 0.0
}}

confidence must be a number between 0.0 and 1.0.""",
            agent = self.reflection_agent,
            expected_output = "JSON learning analysis"
        )

    def _parse_json_from_result(self, result_str):
        result_str = str(result_str)
        if '```json' in result_str:
            parts = result_str.split('```json')
            if len(parts) > 1 and '```' in parts[1]:
                result_str = parts[1].split('```')[0].strip()
        elif '```' in result_str:
            parts = result_str.split('```')
            if len(parts) > 2:
                result_str = parts[1].strip()
        return json.loads(result_str)

    def process_document(self, pdf_path: str = "file.pdf"):
        print(f"Processing : {pdf_path}")

        if not os.path.exists(pdf_path):
            print("File not found")
            return None

        # Extract raw text from pdf
        document_text = self.extract_text_from_pdf(pdf_path)
        print(f"Extracted {len(document_text)} characters from document")

        # Run all three tasks in a single sequential Crew
        extraction_task = self.create_extraction_task(document_text)
        validation_task = self.create_validation_task("{{previous_task_output}}")

        crew = Crew(
            agents=[self.extraction_agent, self.validation_agent],
            tasks=[extraction_task, validation_task],
            process=Process.sequential
        )
        crew.kickoff()

        # Parse extraction result
        try:
            extraction_data = self._parse_json_from_result(extraction_task.output.raw)
        except Exception as e:
            print(f"Error parsing extraction: {e}")
            return None

        # Parse validation result
        try:
            validation_data = self._parse_json_from_result(validation_task.output.raw)
        except Exception as e:
            print(f"Error parsing validation: {e}")
            return {"extraction": extraction_data, "validation": None, "reflection": None, "memory_count": len(self.memory)}

        print("Extraction Result:", extraction_data)
        print("Validation Result:", validation_data)

        # Step 3: reflect on mistakes (only when validation finds errors)
        reflection_data = None

        if not validation_data.get("is_valid"):
            print("Errors Found - running self-reflection....")
            reflection_task = self.create_reflection_task(
                document_text,
                extraction_task.output.raw,
                str(validation_data.get("errors", []))
            )
            reflection_crew = Crew(
                agents=[self.reflection_agent],
                tasks=[reflection_task],
                process=Process.sequential
            )
            reflection_crew.kickoff()

            try:
                reflection_data = self._parse_json_from_result(reflection_task.output.raw)
                learning = {
                    "id": f"L{len(self.memory)+1:03d}",
                    "timestamp": datetime.now().isoformat(),
                    "mistake": reflection_data.get("mistake_description"),
                    "correction": reflection_data.get("correction_rule"),
                    "confidence": float(reflection_data.get("confidence", 0.0))
                }

                self.memory.append(learning)
                # Cap memory to avoid unbounded growth
                if len(self.memory) > MAX_MEMORY_ENTRIES:
                    self.memory = self.memory[-MAX_MEMORY_ENTRIES:]
                self.save_memory()
                print(f"Learning Saved : {learning['correction']}")
            except Exception as e:
                print(f"Error parsing reflection: {e}")
                reflection_data = {}
        else:
            print("No errors found - no reflection needed")

        return {
            "extraction": extraction_data,
            "validation": validation_data,
            "reflection": reflection_data,
            "memory_count": len(self.memory)
        }

def main():
    processor = DocumentProcessor()
    print("CrewAI self reflection paystub extractor")
    print("="*50)

    result = processor.process_document("file.pdf")

    if result:
        print(f"\nRESULTS")
        print('-'*30)
        print(f"    Confidence : {result['extraction'].get('confidence', 'N/A')}")
        valid = result['validation'].get('is_valid', False) if result['validation'] else False
        print(f"    Valid : {valid}")
        print(f"    Total learning stored: {result['memory_count']}")

        if result['validation']:
            errors = result['validation'].get("errors", [])
            if errors:
                print(f"Errors found : {len(errors)}")
                for err in errors:
                    print(f" - [{err.get('field')}] {err.get('message')}")

        if result.get('reflection'):
            correction = result['reflection'].get('correction_rule', 'N/A')
            print(f"\nReflection : {correction}")

        if processor.memory:
            print("\nMemory (last 2 learnings)")
            print("-"*30)
            for learning in processor.memory[-2:]:
                print(f"{learning['id']}: {learning['correction']}")

if __name__ == "__main__":
    main()
