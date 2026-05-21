Validate the Linkedin post for quality, accuracy, and authenticity.

POST CONTENT: $post_content
ORIGINAL RESEARCH : $research_insights

EXPECTED TONE: $tone

VALIDATION CHECKLIST:
1. Accuracy : Do claims match research data?
2. Authenticity : Does it sound genuine, not robotic?
3. Engagement: Is this hook compelling enough to stop scrolling?
4. Linkedin cliches: Flag overused phrases
5. Tone consistency: Matches requested tone?
6. Structure: Proper formatting and flow?

CRINGE FLAGS TO AVOID:
- "I'm humbled to announce....."
- "Excited to share....."
- Generic motivational quotes
- Excessive self-promotion
- "Game changer", "disruptive", "synergy"

Return JSON:
{
    "validation_passed": true,
    "score": "1-10 rating",
    "accuracy_issues": ["any factual problems"],
    "quality_issues": ["areas of improvement"],
    "cringe_flags": ["cliche phrases found"],
    "suggestions": ["specific improvements"],
    "final_verdict": "ready to post / needs revision"
}