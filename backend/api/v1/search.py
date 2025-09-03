from fastapi import APIRouter, Response, status
from fastapi.responses import JSONResponse
from backend.agents.relevant_docs_agent import RelevantDocsAgent

router = APIRouter()

@router.get("/search")
async def search(query: str, response: Response):
  agent = RelevantDocsAgent()
  # agent_response =  {"query":"show me business locations in walton lahore","result":[{"api_name":"LocationIQ API","result":[{"place_id":"333471005445","osm_type":"way","osm_id":"699337362","licence":"https://locationiq.com/attribution","lat":"31.498965","lon":"74.383316","display_name":"Cantonment Institute of Management and Land Administration Walton Cantt Lahore, Cantonment, Lahore, Lahore, Punjab, Pakistan","boundingbox":["31.4986927","31.4992382","74.3830414","74.3835883"],"importance":0.25}]}]}
  agent_response = agent.run(query)

  print(agent_response["api_results"][0].result)

  items = agent_response["api_results"][0].result
  if isinstance(items, list):
    return JSONResponse(status_code=status.HTTP_200_OK, content={"query": query, "result": items})
  elif isinstance(items, dict) and "error" in items:
    return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"query": query, "error": items["error"]})
  else:
    return JSONResponse(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, content={"query": query, "error": "Unknown error"})
