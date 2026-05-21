import json
import os
import yaml
from datetime import datetime, timezone
from string import Template
from typing import Dict, List
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM
from tavily import TavilyClient

load_dotenv()

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "v1")
MEMORY_FILE = os.path.join(_BASE_DIR, "memory", "posts_history.json")


class PromptLoader:
    _ALLOWED_VERSIONS = {"v1", "v2"}

    def __init__(self, version: str = PROMPT_VERSION):
        if version not in self._ALLOWED_VERSIONS:
            raise ValueError(f"Invalid prompt version '{version}'. Allowed: {self._ALLOWED_VERSIONS}")
        self.dir = os.path.join(_BASE_DIR, "prompts", version)

    def load_agent(self, name: str) -> dict:
        with open(os.path.join(self.dir, f"{name}_agent.yaml")) as f:
            return yaml.safe_load(f)

    def load_task(self, name: str) -> Template:
        with open(os.path.join(self.dir, f"{name}_task.md")) as f:
            return Template(f.read())

    def load_prompt(self, name: str) -> Template:
        with open(os.path.join(self.dir, f"{name}_prompt.md")) as f:
            return Template(f.read())


class MemoryManager:
    def __init__(self, memory_file: str = MEMORY_FILE):
        self.memory_file = memory_file
        os.makedirs(os.path.dirname(memory_file), exist_ok=True)
        self.history: List[dict] = self._load()

    def _load(self) -> List[dict]:
        if os.path.exists(self.memory_file):
            with open(self.memory_file) as f:
                return json.load(f)
        return []

    def save(self, entry: dict):
        entry["timestamp"] = datetime.now(timezone.utc).isoformat()
        self.history.append(entry)
        with open(self.memory_file, "w") as f:
            json.dump(self.history, f, indent=2)

    def get_relevant(self, topic: str, n: int = 3) -> List[dict]:
        topic_words = set(topic.lower().split())
        scored = [
            (len(topic_words & set(e.get("topic", "").lower().split())), e)
            for e in self.history
        ]
        scored.sort(key=lambda x: (x[0], x[1].get("timestamp", "")), reverse=True)
        return [e for _, e in scored[:n]]

    def format_context(self, topic: str) -> str:
        relevant = self.get_relevant(topic)
        if not relevant:
            return "No previous posts found in memory."
        lines = ["PREVIOUS POSTS ON SIMILAR TOPICS (style reference — avoid repetition):"]
        for i, entry in enumerate(relevant, 1):
            lines.append(
                f"\n--- Post {i} | Topic: {entry.get('topic')} | "
                f"Validator: {entry.get('validation_score', 'N/A')}/10 | "
                f"Judge: {entry.get('judge_score', 'N/A')}/10 | "
                f"Tone: {entry.get('tone')} ---"
            )
            lines.append(entry.get("post_content", "")[:400])
        return "\n".join(lines)


class LLMJudge:
    def __init__(self, prompt_loader: PromptLoader):
        api_key = os.getenv("GEMINI_API_KEY")
        self.enabled = bool(api_key)
        if self.enabled:
            self.llm = LLM(
                model="gemini/gemini-2.0-flash",
                api_key=api_key,
                temperature=0.1,
                max_tokens=1024,
            )
            self.template = prompt_loader.load_prompt("judge")

    def evaluate(self, post_content: str, topic: str, tone: str, post_type: str) -> dict:
        if not self.enabled:
            print("  [Judge] Skipped — GEMINI_API_KEY not set.")
            return {"overall_score": None, "verdict": "judge disabled — set GEMINI_API_KEY"}

        prompt = self.template.safe_substitute(
            post_content=post_content,
            topic=topic,
            tone=tone,
            post_type=post_type,
        )
        try:
            raw = self.llm.call([{"role": "user", "content": prompt}])
            if "```json" in raw:
                raw = raw.split("```json")[1].split("```")[0].strip()
            elif "```" in raw:
                raw = raw.split("```")[1].split("```")[0].strip()
            return json.loads(raw)
        except Exception as e:
            print(f"  [Judge] Evaluation failed: {e}")
            return {"overall_score": None, "verdict": "judge error"}
      
class LinkedInGenerator:
    def __init__(self):
        self.llm = LLM(
            model=f"bedrock/{os.getenv('AWS_MODEL_ID')}",
            temperature=0.7,
            max_tokens=4096,
        )
        self.tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        self.prompts = PromptLoader()
        self.memory = MemoryManager()
        self.judge = LLMJudge(self.prompts)
        
        self.research_agent = self._build_agent("research")
        self.writer_agent = self._build_agent("writer")
        self.validator_agent = self._build_agent("validator")
        
    def _build_agent(self,name):
        cfg = self.prompts.load_agent(name)
        return Agent(
            role = cfg["role"],
            goal = cfg['goal'],
            backstory = cfg['backstory'],
            llm = self.llm,
            verbose=True
        )
        
    def _build_task(self, task_name, agent:Agent, **kwargs):
        description = self.prompts.load_task(task_name).safe_substitute(**kwargs)
        return Task(
            description=description,
            agent=agent,
            expected_output = f"JSON output for {task_name} task"
        )
        
    def _research_topic(self,topic):
        try:
            queries = [
                f"{topic} recent statistics",
                f"{topic} trends recent news",
                f"{topic} expert opinions insights"
            ]
            data = {"topic":topic, "key_facts":[],"trending_angles":[],"sources":[]}
            for query in queries:
                resp = self.tavily.search(query=query, search_depth="advanced",max_results=3)
                for r in resp.get("results",[]):
                    data['sources'].append({
                        "title":r.get("title",""),
                        "url":r.get("url",""),
                        "content":r.get("content", "")[:300], #summarize 500
                    })
            return data
        except Exception as e:
            print(f"Research failed: {e}")
            return {"topic":topic, "key_facts":[], "trending_angles":[], "sources":[]}
        
    def _run_crew(self,agent:Agent, task:Task):
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, llm=self.llm, verbose=False)
        return str(crew.kickoff())
                    
    def _parse_json(self, raw):
        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0].strip()
        elif "```" in raw:
            raw = raw.split("```")[1].split("```")[0].strip()
        return json.loads(raw)
    
    def generate_post(self, topic, tone:str="professional", post_type:str="thought-leader"):
        print(f"\nGenerating LinkedIn post- topic :{topic} | tone :{tone} | type :{post_type}")
        print("-"*60)
        
        #Step-1 Research topic
        print("Step-1: Researching topic.....")
        raw_research = self._research_topic(topic)
        research_task = self._build_task(
            "research",
            agent=self.research_agent,
            topic=topic,
            post_type=post_type,
            research_data = json.dumps(raw_research, indent=2),
        )
        research_insights = self._run_crew(self.research_agent, research_task)
        print("Research completed.")
        
        #Step-2 Write (memory context injected so wroter avoids repe)
        print("\nStep-2: Writing post draft.....")
        memory_context = self.memory.format_context(topic)
        writing_task = self._build_task(
            "writing",self.writer_agent,
            topic=topic,tone=tone,post_type=post_type,
            research_insights=research_insights,
            memory_context=memory_context,
        )
        writing_raw = self._run_crew(self.writer_agent, writing_task)
        print("Drafting completed.")
        
        try:
            post_data = self._parse_json(writing_raw)
        except Exception as e:
            print(f"Parsing failed: {e}")
            return None
        
        #Step-3 Validator
        print("Step-3: Validating post (CrewAI validator)")
        validation_task = self._build_task(
            "validation", agent=self.validator_agent,
            post_content=post_data.get("post_content",""), 
            research_insights=research_insights,
            tone=tone
        )
        validation_raw = self._run_crew(self.validator_agent, validation_task)
        print(f"Validation completed.")
        
        try:
            validation_data = self._parse_json(validation_raw)
        except Exception as e:
            print(f"Validation parsing failed: {e}")
            validation_data = {"validation_passed":False, "score":0}
            
        #Step-4 Independant LLM-as-a Judge
        print("Step-4: Final evaluation (LLM Judge)")
        judge_data = self.judge.evaluate(
            post_content=post_data.get("post_content",""), 
            topic=topic, 
            tone=tone, 
            post_type=post_type
        )
        print("Judge Evaluation Complete")
        
        #persist to memory (include both scores for future contx)
        self.memory.save({
            "topic":topic,
            "post_content":post_data.get("post_content",""),
            "tone":tone,
            "post_type":post_type,
            "validation_score":validation_data.get("score",0),
            "judge_score":judge_data.get("overall_score"),
            "prompt_version":PROMPT_VERSION
        })
        
        return {
            "post":post_data,
            "validation":validation_data,
            "judge":judge_data,
            "research_sources":len(raw_research.get("sources", []))
        }
            
def _print_score_bar(label, score, width:int=10):
    if score is None:
        print(f"    {label:<22}: N/A")
        return
    if isinstance(score,str) and "/" in score:
        score = score.split("/")[0].strip()
    try:
        score = float(score)
    except (ValueError, TypeError):
        print(f"{label:<22}: N/A")
        return
    filled = min(round(score),width)
    bar = "█" * filled + "░" * (width - filled)
    print(f"    {label:<22} {bar} {score}/10")
    
def main():
    generator = LinkedInGenerator()
    print(f"Linkedin Post Generator")
    print("="*40)
    
    topic = input("Enter topic for LinkedIn post: ").strip()
    if not topic:
        print("Topic cannot be empty. it is required!")
        return
    
    print(f"\nTone options : professional, casual, though-leader")
    tone = input("Enter tone for the post (default: professional): ").strip() or "professional"
    print(f"\nPost Type: story, hot-take, announcement, lesson-learned, though-leader")
    post_type = input("Enter post type (default: though-leader): ").strip() or "though-leader"
    
    result = generator.generate_post(topic, tone, post_type)
    if not result:
        print("Failed to generate post. Please try again")
        return
    print("\n"+ "=" * 60)
    print("Generating Linkedin Post")
    print("="*60)
    print(result['post']["post_content"])
    print("="*60)
    
    #Scores
    print("\nEvaluation Scores:")
    v = result['validation']
    j = result['judge']
    _print_score_bar("Validator Score (Claude)", v.get("score"))
    _print_score_bar("Judge Score (Gemini)", j.get("overall_score"))
    if j.get("overall_score") is not None:
        print()
        _print_score_bar("  Hook",j.get('hook_score',"NA"))
        _print_score_bar("  Authenticity",j.get('authenticity_score',"NA"))
        _print_score_bar("  Clarity",j.get('clarity_score',"NA"))
        _print_score_bar("  Engagement",j.get('engagement_score',"NA"))
        _print_score_bar("  Tone Match",j.get('tone_match_score',"NA"))
        
    print(f"\nWord Count:   {result['post'].get('word_count','N/A')}")
    print(f"Research Sources Used: {result.get('research_sources','N/A')}")
    print(f"Prompt version: {PROMPT_VERSION}")
    
    #validator suggestions
    if v.get("suggestions"):
        print("\nValidator Suggestions:")
        for s in v["suggestions"]:
            print(f" - {s}")
            
    #feedback judge
    if j.get("strengths"):
        print("\nJudge Feedback:")
        print("Strengths:")
        for s in j["strengths"]:
            print(f" - {s}")
    if j.get("weaknesses"):
        print("Weaknesses:")
        for w in j["weaknesses"]:
            print(f" - {w}")
    if j.get("deductions"):
        print("JUdge Deductions:")
        for d in j["deductions"]:
            print(f" - {d}")
    
    print(f"\n Validator verdict : {v.get('final_verdict', 'NA')}")
    print(f"Judge Verdict:  {j.get('verdict', 'NA')}")
    
if __name__ == "__main__":
    main()
    
    
    
    
    
        
    