from sanic.blueprints import Blueprint

blueprint = Blueprint("/sensitivity")


@blueprint.get("/location")
async def get_sensitivity(request):
    pass
