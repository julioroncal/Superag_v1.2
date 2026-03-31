"""Skill management routes.

Endpoints:
  GET    /api/skills                         — list all skills (all namespaces)
  GET    /api/skills/{namespace}              — list skills for a namespace
  GET    /api/skills/{namespace}/{skill_type} — get specific skill
  PUT    /api/skills/{namespace}/{skill_type} — create/update skill
  DELETE /api/skills/{namespace}/{skill_type} — delete skill
"""

from fastapi import APIRouter, HTTPException, Depends

from app.auth import verify_api_key

router = APIRouter(dependencies=[Depends(verify_api_key)])


@router.get("/skills")
async def list_all():
    from app.services.skill_store import list_all_skills
    skills = list_all_skills()
    return {"skills": [s.model_dump() for s in skills]}


@router.get("/skills/{namespace}")
async def list_namespace_skills(namespace: str):
    from app.services.skill_store import list_skills
    skills = list_skills(namespace)
    return {"namespace": namespace, "skills": [s.model_dump() for s in skills]}


@router.get("/skills/{namespace}/{skill_type}")
async def get_skill_endpoint(namespace: str, skill_type: str):
    from app.services.skill_store import get_skill
    skill = get_skill(namespace, skill_type)
    if skill is None:
        return {"skill": None}
    return {"skill": skill.model_dump()}


@router.put("/skills/{namespace}/{skill_type}")
async def upsert_skill_endpoint(namespace: str, skill_type: str, body: dict):
    from app.services.skill_store import upsert_skill

    skill_name = body.get("skill_name", "")
    skill_content = body.get("skill_content", "")

    if not skill_content.strip():
        raise HTTPException(status_code=400, detail="skill_content é obrigatório")

    skill = upsert_skill(
        namespace=namespace,
        skill_type=skill_type,
        skill_name=skill_name or skill_type,
        skill_content=skill_content,
    )
    return {"skill": skill.model_dump()}


@router.delete("/skills/{namespace}/{skill_type}")
async def delete_skill_endpoint(namespace: str, skill_type: str):
    from app.services.skill_store import delete_skill
    deleted = delete_skill(namespace, skill_type)
    return {"deleted": deleted, "namespace": namespace, "skill_type": skill_type}
