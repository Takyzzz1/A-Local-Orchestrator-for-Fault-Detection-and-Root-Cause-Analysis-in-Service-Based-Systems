"""Build review-only external catalogue from pinned public source archives."""
from collections import Counter
import csv
import json
import os
from pathlib import Path
import re
from urllib.request import urlretrieve
from zipfile import ZipFile

import yaml

OUT = Path("runs/rcaeval-v2/name-rule-external")
SOURCES = {
    "petclinic": ("spring-petclinic/spring-petclinic-microservices", "13ada3ceb08d51569ce8a0fbb20f34ca64a6ef8c"),
    "istio": ("istio/istio", "7ad7c622e7df8d660142ae9e4359f47b23f3b6c2"),
    "tea": ("DescartesResearch/TeaStore", "34b37f7e7be433ce72d5f9455e66922a13116749"),
    "dsb": ("delimitrou/DeathStarBench", "6ecb09706140f8730b5385c08f1386c654c3c526"),
    "eshop": ("dotnet-architecture/eShopOnContainers", "b6965936842cab32553543c1abe8a68714956f44"),
}
SYSTEMS = {
    "Spring PetClinic Microservices": ("petclinic", "docker-compose.yml"),
    "Istio Bookinfo": ("istio", "samples/bookinfo/platform/kube/bookinfo.yaml"),
    "TeaStore": ("tea", "examples/docker/docker-compose_default.yaml"),
    "DeathStarBench Social Network": ("dsb", "socialNetwork/docker-compose.yml"),
    "DeathStarBench Hotel Reservation": ("dsb", "hotelReservation/docker-compose.yml"),
    "eShopOnContainers": ("eshop", "src/docker-compose.yml"),
}


class Source:
    def __init__(self, key):
        repo, sha = SOURCES[key]
        self.url = f"https://github.com/{repo}/blob/{sha}/"
        path = Path(os.environ["TEMP"])/f"logrca-ext-{key}.zip"
        if not path.exists():
            urlretrieve(f"https://codeload.github.com/{repo}/zip/{sha}", path)
        self.zip = ZipFile(path)
        self.paths = {p.split("/",1)[1]:p for p in self.zip.namelist()
                      if "/" in p and not p.endswith("/") and p.split("/",1)[0].endswith(sha)}
        if not self.paths:
            raise ValueError(f"Archive does not match pinned commit: {key}")

    def locate(self, suffix, prefix=""):
        found = [p for p in self.paths if p.startswith(prefix) and p.endswith(suffix) and "/src/test/" not in p]
        if len(found) != 1:
            raise ValueError(f"Expected one file for {suffix}: {found}")
        return found[0]

    def lines(self, path):
        return self.zip.read(self.paths[path]).decode("utf-8-sig").splitlines()

    def evidence(self, suffix, marker, span=4, prefix=""):
        path = self.locate(suffix, prefix)
        content = self.lines(path)
        start = next((i for i,l in enumerate(content,1) if marker in l),None)
        if start is None:
            raise ValueError(f"Evidence not found: {path}: {marker}")
        return f"{self.url}{path}#L{start}-L{min(len(content),start+span)}"


def row(label, suffix, marker, note):
    return label,suffix,marker,note


P = {
    "config-server": row("support-other","ConfigServerApplication.java","@EnableConfigServer","Serves externalized configuration."),
    "discovery-server": row("support-other","DiscoveryServerApplication.java","@EnableEurekaServer","Provides service discovery."),
    "customers-service": row("business-other","OwnerResource.java",'@GetMapping(value = "/{ownerId}")',"Owner and companion-animal records."),
    "visits-service": row("business-other","VisitResource.java",'@PostMapping("owners/*/pets/{petId}/visits")',"Creates clinical visits."),
    "vets-service": row("business-other","VetResource.java","@GetMapping","Reads veterinary practitioner records."),
    "genai-service": row("business-other","VectorStoreController.java","loadVetDataToVectorStoreOnStartup","Application-facing veterinary assistant loads veterinarian records. Confirm role boundary."),
    "api-gateway": row("edge-api-other","spring-petclinic-api-gateway/src/main/resources/application.yml","routes:","Spring Cloud Gateway routes external requests to application APIs."),
}
T = {
    "registry": row("support-other","/registry/rest/RegistryREST.java",'@Path("services")',"Registers and resolves service locations."),
    "db": row("data-mysql","utilities/tools.descartes.teastore.database/Dockerfile","FROM mariadb","MariaDB is used via the MySQL protocol. Validate whether the data-mysql label is intended to include MariaDB."),
    "persistence": row("business-other","/persistence/rest/ProductEndpoint.java",'@Path("products")',"Application persistence façade exposes product operations. JDBC connectivity alone is not a datastore deployment."),
    "auth": row("security-other","AuthUserActionsRest.java",'@Path("login")',"Checks credentials. Also owns cart/order actions; confirm primary role."),
    "image": row("business-other","ImageProviderEndpoint.java",'@Path("getProductImages")',"Provides product images as application content."),
    "recommender": row("business-other","RecommendEndpoint.java",'@Path("recommend")',"Returns product recommendations."),
    "webui": row("edge-api-storefront","CategoryServlet.java",'@WebServlet("/category")',"Serves storefront category pages."),
}
S = {
    "social-graph-service": row("business-other","SocialGraphHandler.h","void SocialGraphHandler::Follow(","Implements the social follow relationship."),
    "compose-post-service": row("business-other","ComposePostHandler.h","void ComposePostHandler::ComposePost(","Orchestrates the creation of a social post."),
    "post-storage-service": row("business-other","PostStorageHandler.h","void PostStorageHandler::StorePost(","Application API writes posts to a separate datastore."),
    "user-timeline-service": row("business-other","UserTimelineHandler.h","void UserTimelineHandler::ReadUserTimeline(","Reads a user's authored-post timeline."),
    "url-shorten-service": row("support-other","UrlShortenHandler.h","void UrlShortenHandler::ComposeUrls(","Shared URL shortening used during post construction. Confirm support versus business."),
    "user-service": row("security-other","UserHandler.h","password_hashed =","Stores salted credentials and owns authentication; also serves user identifiers."),
    "media-service": row("business-other","MediaHandler.h","void MediaHandler::ComposeMedia(","Builds media references for posts."),
    "text-service": row("business-other","TextHandler.h","void TextHandler::ComposeText(","Processes text for a post."),
    "unique-id-service": row("support-other","UniqueIdHandler.h","UniqueIdHandler::ComposeUniqueId","Shared identifier generation for application objects."),
    "user-mention-service": row("business-other","UserMentionHandler.h","void UserMentionHandler::ComposeUserMentions(","Resolves mentions in posts."),
    "home-timeline-service": row("business-other","HomeTimelineHandler.h","void HomeTimelineHandler::ReadHomeTimeline(","Reads the home feed."),
    "nginx-thrift": row("edge-api-other","socialNetwork/nginx-web-server/conf/nginx.conf","location /api/user/register","External HTTP to Thrift entry point."),
    "media-frontend": row("edge-api-other","socialNetwork/media-frontend/conf/nginx.conf","location /upload-media","External media upload HTTP endpoint."),
}
H = {
    "frontend": row("edge-api-other","hotelReservation/services/frontend/server.go",'mux.Handle("/recommendations"',"Public HTTP handler serving application operations."),
    "consul": row("support-other","hotelReservation/services/frontend/server.go",'fmt.Sprintf("consul://',"The frontend resolves service clients through the Consul deployment. See also the manifest image and dependency."),
    "profile": row("business-other","hotelReservation/services/profile/server.go","func (s *Server) GetProfiles","Returns hotel profile information."),
    "search": row("business-other","hotelReservation/services/search/server.go","func (s *Server) Nearby","Searches nearby hotels."),
    "geo": row("business-other","hotelReservation/services/geo/server.go","func (s *Server) Nearby","Computes nearby hotel locations."),
    "rate": row("business-other","hotelReservation/services/rate/server.go","func (s *Server) GetRates","Returns booking rates."),
    "review": row("business-other","hotelReservation/services/review/server.go","func (s *Server) GetReviews","Returns hotel reviews."),
    "attractions": row("business-other","hotelReservation/services/attractions/server.go","func (s *Server) NearbyRest","Returns nearby attractions."),
    "recommendation": row("business-other","hotelReservation/services/recommendation/server.go","func (s *Server) GetRecommendations","Computes hotel recommendations."),
    "user": row("security-other","hotelReservation/services/user/server.go","func (s *Server) CheckUser","Verifies username/password."),
    "reservation": row("business-other","hotelReservation/services/reservation/server.go","func (s *Server) MakeReservation","Creates bookings."),
}
I = {
    "details": row("business-other","samples/bookinfo/src/details/details.rb","'publisher' =>","Returns bibliographic details."),
    "ratings": row("business-other","samples/bookinfo/src/ratings/ratings.js",r"dispatcher.onGet(/^\/ratings","Provides per-book rating data. The primary manifest deploys the v1 service."),
    "reviews": row("business-other","LibertyRestEndpoint.java",'@Path("/reviews/{productId}")',"Serves authored reviews for a product."),
    "productpage": row("edge-api-storefront","samples/bookinfo/networking/bookinfo-gateway.yaml","/productpage","Public product UI routed from the gateway."),
}
E = {
    "rabbitmq": row("messaging-other","EventBusRabbitMQ.cs","public void Publish","Application event transport. Manifest independently specifies the broker image."),
    "identity-api": row("security-other","src/Services/Identity/Identity.API/ProgramExtensions.cs","AddIdentityServer","Runs the identity provider."),
    "basket-api": row("business-cart","src/Services/Basket/Basket.API/Controllers/BasketController.cs","_eventBus.Publish(eventMessage)","Basket API publishes the checkout event."),
    "catalog-api": row("business-catalog","src/Services/Catalog/Catalog.API/Controllers/CatalogController.cs","PublishThroughEventBusAsync(priceChangedEvent)","Catalog item update publishes product price changes."),
    "ordering-api": row("business-order","OrdersController.cs","GetOrders","Exposes order retrieval."),
    "ordering-backgroundtasks": row("business-order","GracePeriodManagerService.cs","BackgroundService","Processes order grace periods. Separate workload from the ordering HTTP API."),
    "payment-api": row("business-payment","src/Services/Payment/Payment.API/IntegrationEvents/EventHandling/OrderStatusChangedToStockConfirmedIntegrationEventHandler.cs","public async Task Handle","Processes payment when order stock is confirmed."),
    "webhooks-api": row("business-other","WebhooksController.cs","SubscribeWebhook(WebhookSubscriptionRequest","Manages application webhook subscriptions; confirm business versus support."),
    "mobileshoppingapigw": row("edge-api-other","src/ApiGateways/Envoy/config/mobileshopping/envoy.yaml","routes:","External mobile shopping reverse proxy."),
    "webshoppingapigw": row("edge-api-other","src/ApiGateways/Envoy/config/webshopping/envoy.yaml","routes:","External web shopping reverse proxy."),
    "mobileshoppingagg": row("edge-api-other","src/ApiGateways/Mobile.Bff.Shopping/aggregator/Startup.cs","endpoints.MapControllers()","Backend for frontend. See deployment and application API routing."),
    "webshoppingagg": row("edge-api-other","src/ApiGateways/Web.Bff.Shopping/aggregator/Startup.cs","endpoints.MapControllers()","Backend for frontend. See deployment and application API routing."),
    "ordering-signalrhub": row("support-other","src/Services/Ordering/Ordering.SignalrHub/Startup.cs","MapHub<NotificationsHub>","Pushes order status to clients. Also consumes bus events; confirm notifications as the primary role."),
    "webspa": row("edge-api-storefront","src/Web/WebSPA/Client/src/modules/app.routes.ts","routes: Routes","Browser shopping storefront."),
    "webmvc": row("edge-api-storefront","src/Web/WebMVC/Startup.cs",'MapControllerRoute("default"',"Public MVC shopping storefront."),
}
CURATED = dict(zip(SYSTEMS,(P,I,T,S,H,E)))
EXCLUDED = {
    "tracing-server":"observability tracing collector","admin-server":"Spring Boot Admin monitoring UI",
    "grafana-server":"monitoring dashboard","prometheus-server":"metrics collection",
    "jaeger-agent":"distributed tracing instrumentation","jaeger":"distributed tracing instrumentation",
    "seq":"log collector and search UI","webstatus":"health-monitoring UI",
    "webhooks-client":"demonstration consumer, not an application workload under review",
}


def line_for(lines, name, key):
    pattern = re.compile(r"^  "+re.escape(name)+r":") if key!="istio" else re.compile(r"^  name: "+re.escape(name)+r"\s*$")
    return next(i for i,l in enumerate(lines,1) if pattern.search(l))


def export(name, rows, fields=None):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    sources={k:Source(k) for k in SOURCES}
    coarse_path=OUT.parent/"gnn0-teacher-dev/L2_COARSE_MAP.csv"
    with coarse_path.open(encoding="utf-8",newline="") as f:
        parents={r["L2_COARSE"]:r["L1"] for r in csv.DictReader(f)}
    labels=[]
    inventory=[]
    provenance=[]
    for system,(key,manifest) in SYSTEMS.items():
        source=sources[key]
        lines=source.lines(manifest)
        docs=list(yaml.safe_load_all("\n".join(lines)))
        if key=="istio":
            entries={d["metadata"]["name"]:d for d in docs if d and d["kind"]=="Service"}
            for d in docs:
                if d and d["kind"]=="Deployment":
                    name=d["metadata"]["name"]
                    canonical=d["spec"]["template"]["metadata"]["labels"]["app"]
                    if canonical not in entries:
                        raise ValueError("Orphan Kubernetes deployment")
                    line=line_for(lines,name,key)
                    inventory.append(dict(system=system,raw=name,service=canonical,status="alias",
                                          reason="Deployment/version is represented by matching Kubernetes Service selector.",
                                          evidence=f"{source.url}{manifest}#L{line}"))
        else:
            entries=docs[0]["services"]
        counts=Counter()
        canonical_seen=set()
        for n,item in entries.items():
            line=line_for(lines,n,key)
            anchor=f"{source.url}{manifest}#L{line}-L{min(len(lines),line+4)}"
            canonical=n.strip().lower()
            if canonical in canonical_seen:
                raise ValueError(f"Unresolved duplicate canonical service: {system}/{n}")
            canonical_seen.add(canonical)
            if n in EXCLUDED:
                inventory.append(dict(system=system,raw=n,service="",status="excluded",reason=EXCLUDED[n],evidence=anchor))
                counts["excluded"]+=1
                continue
            image=item.get("image","")
            if n in CURATED[system]:
                coarse, suffix, marker, note=CURATED[system][n]
                evidence=anchor+" | "+source.evidence(suffix,marker,prefix=manifest.split("/")[0]+"/" if key=="dsb" else "")
                if key=="eshop" and n=="rabbitmq":
                    evidence+=" | "+source.evidence("EventBusRabbitMQ.cs","_consumerChannel.BasicConsume(")
                if key=="tea" and n=="db":
                    evidence+=" | "+source.evidence("META-INF/persistence.xml","jdbc:mysql://",span=0)
                l1=parents[coarse]
            elif image.startswith(("mongo","redis")):
                coarse="data-mongodb" if image.startswith("mongo") else "data-redis"
                l1=parents[coarse]
                evidence=anchor
                note="Standalone data engine evidenced by the image declaration and separate workload."
            elif image.startswith("memcached") or "/mssql/" in image:
                coarse=""
                l1="data"
                evidence=anchor
                note="Standalone cache or SQL Server. Existing L2_COARSE has no matching data class."
            else:
                raise ValueError(f"Unreviewed identity: {system}/{n}")
            labels.append(dict(system=system,service=canonical,evidence=evidence,label_L1=l1,label_L2_COARSE=coarse,note=note))
            inventory.append(dict(system=system,raw=n,service=canonical,status="retained",reason="Distinct application or supporting data/messaging workload evidenced in deployment.",evidence=anchor))
            counts["retained"]+=1
        repo,sha=SOURCES[key]
        provenance.append(dict(system=system,repo="https://github.com/"+repo,commit=sha,manifest=manifest,
                               retained=counts["retained"],excluded_primary=counts["excluded"]))
    tea=sources["tea"]
    inventory.append(dict(system="TeaStore",raw="rabbitmq",service="",status="excluded",
                          reason="Optional Kieker telemetry transport. Outside application default manifest.",
                          evidence=tea.evidence("examples/docker/docker-compose_rabbitmq.yaml","teastore-kieker-rabbitmq")))
    export("EXTERNAL_SYSTEMS.csv",provenance)
    export("EXTERNAL_IDENTITIES.csv",inventory)
    assert len({(r["system"],r["service"]) for r in labels})==len(labels)
    export("EXTERNAL_LABELS_TODO.csv",labels,["system","service","evidence","label_L1","label_L2_COARSE","note"])
    print(json.dumps({"proposed":len(labels),"L1":dict(Counter(r["label_L1"] for r in labels)),
                      "unmapped_L2":sum(not r["label_L2_COARSE"] for r in labels),
                      "inventory":dict(Counter(r["status"] for r in inventory))},indent=2))


if __name__=="__main__":
    main()
