"""Prepare a review catalogue for external-2 using deployment and code evidence."""
import csv
import json
from collections import Counter
from pathlib import Path
import re

import yaml

from build_external_name_catalog import SOURCES, Source

OUT=Path("runs/rcaeval-v2/name-rule-external-2")
SOURCES.update({
    "robot":("instana/robot-shop","55292e2199f2fb00a165b1f7d3045fe7f8922038"),
    "piggy":("sqshq/piggymetrics","6bb2cf9ddbca980b664d3edbb6ff775d75369278"),
    "ftgo":("microservices-patterns/ftgo-application","558dfc53b11d30a5f1d995c0c6d58d5106c28189"),
    "lakeside":("Microservice-API-Patterns/LakesideMutual","357ca2db7e6b814fce663183f2be954b051e6be4"),
})
SYSTEMS={
    "DeathStarBench Media Microservices":("dsb","mediaMicroservices/docker-compose.yml"),
    "Stan's Robot Shop":("robot","docker-compose.yaml"),
    "PiggyMetrics":("piggy","docker-compose.yml"),
    "FTGO":("ftgo","docker-compose.yml"),
    "Lakeside Mutual":("lakeside","docker-compose.yml"),
}
L1={"edge-api","security","business","data","messaging","support"}


class ExternalSource(Source):
    def locate(self, suffix, prefix=""):
        if suffix.startswith(prefix) and suffix in self.paths:
            return suffix
        return super().locate(suffix, prefix)

MEDIA={
    "unique-id-service":("support","UniqueIdHandler.h","void UniqueIdHandler::UploadUniqueId","Generates identifiers for reviews."),
    "movie-id-service":("business","MovieIdHandler.h","void MovieIdHandler::UploadMovieId","Resolves movie identifiers for review composition."),
    "text-service":("business","TextHandler.h","void TextHandler::UploadText","Processes text for a review."),
    "rating-service":("business","RatingHandler.h","void RatingHandler::UploadRating","Processes a movie rating."),
    "user-service":("security","UserHandler.h","void UserHandler::RegisterUser(","Registers users and stores credentials. ambiguous: profile lookup is also exposed."),
    "compose-review-service":("business","ComposeReviewHandler.h","void ComposeReviewHandler::_ComposeAndUpload","Assembles a review from component data and triggers storage."),
    "review-storage-service":("business","ReviewStorageHandler.h","void ReviewStorageHandler::StoreReview","Application review storage API writes into a separate database."),
    "user-review-service":("business","UserReviewHandler.h","void UserReviewHandler::UploadUserReview","Maintains review views by author."),
    "movie-review-service":("business","MovieReviewHandler.h","void MovieReviewHandler::UploadMovieReview","Maintains review views by movie."),
    "nginx-web-server":("edge-api","mediaMicroservices/nginx-web-server/conf/nginx.conf","location /wrk2-api/review/compose","Exposes HTTP endpoints for application operations."),
    "cast-info-service":("business","CastInfoHandler.h","void CastInfoHandler::ReadCastInfo","Serves cast information."),
    "plot-service":("business","PlotHandler.h","void PlotHandler::ReadPlot","Serves the movie plot."),
    "movie-info-service":("business","MovieInfoHandler.h","void MovieInfoHandler::ReadMovieInfo","Serves movie information."),
}
ROBOT={
    "mongodb":("data","mongo/Dockerfile","FROM mongo:","Deploys MongoDB as a separate workload."),
    "redis":("data","docker-compose.yaml","image: redis:","Separate Redis process for application state."),
    "rabbitmq":("messaging","dispatch/main.go",'rabbitChan.Consume("orders"',"Manifest deploys the broker used by the application order consumer."),
    "catalogue":("business","catalogue/server.js","app.get('/products'","Exposes product catalogue endpoints."),
    "user":("security","user/server.js","app.post('/login'","Performs login and registration. ambiguous: also stores order history."),
    "cart":("business","cart/server.js","app.get('/cart/:id'","Manages shopping cart state."),
    "mysql":("data","mysql/Dockerfile","FROM mysql:","Separate MySQL database image."),
    "shipping":("business","shipping/Controller.java",'@GetMapping("/calc/{id}")',"Calculates shipping charges."),
    "ratings":("business","RatingsService.php","QUERY_UPDATE_RATINGS_BY_SKU","Updates ratings by product SKU."),
    "payment":("business","payment/payment.py","@app.route('/pay/<id>'","Processes payment; a successful checkout emits an event."),
    "dispatch":("business","dispatch/main.go",'rabbitChan.Consume("orders"',"Consumes orders for fulfillment. ambiguous: entry point is a queue consumer, with dispatch as application role."),
    "web":("edge-api","web/Dockerfile","FROM nginx:","Deploys the public storefront HTTP frontend."),
}
PIGGY={
    "config":("support","ConfigApplication.java","@EnableConfigServer","Serves shared application configuration."),
    "registry":("support","RegistryApplication.java","@EnableEurekaServer","Runs service registration and discovery."),
    "gateway":("edge-api","GatewayApplication.java","@EnableZuulProxy","Routes public requests to application services."),
    "auth-service":("security","AuthApplication.java","@EnableResourceServer","Manages authenticated identities."),
    "account-service":("business","AccountController.java",'@RequestMapping(path = "/current", method = RequestMethod.PUT)',"Updates financial account data."),
    "statistics-service":("business","StatisticsController.java",'@RequestMapping(value = "/{accountName}", method = RequestMethod.GET)',"Serves financial account statistics."),
    "notification-service":("support","README.md","Scheduled worker collects required information","Sends scheduled account reminders. ambiguous: user-facing feature with a support role."),
}
FTGO={
    "zookeeper":("support","docker-compose.yml","KAFKA_ZOOKEEPER_CONNECT","Coordinates deployed Kafka brokers."),
    "kafka":("messaging","README.adoc","communicate using the Apache Kafka message broker","Transports application events."),
    "mysql":("data","mysql/Dockerfile","FROM eventuateio/eventuate-mysql8","Runs the relational data engine."),
    "cdc-service":("messaging","docker-compose.yml","EVENTUATE_CDC_READER_READER1_TYPE: mysql-binlog","Reads database changes and relays events to Kafka. ambiguous: workflow infrastructure versus messaging."),
    "ftgo-consumer-service":("business","ConsumerController.java",'@RequestMapping(path="/consumers")',"Creates and retrieves customer domain entities."),
    "ftgo-order-service":("business","/orderservice/web/OrderController.java",'@RequestMapping(path = "/orders")',"Exposes order operations."),
    "ftgo-kitchen-service":("business","KitchenController.java",'@RequestMapping(path="/tickets/{ticketId}/accept"',"Processes kitchen ticket acceptance."),
    "ftgo-restaurant-service":("business","/restaurantservice/web/RestaurantController.java",'@RequestMapping(path = "/restaurants")',"Manages restaurant domain data."),
    "ftgo-accounting-service":("business","AccountsController.java",'@RequestMapping(path="/accounts")',"Exposes application accounting information."),
    "ftgo-delivery-service":("business","DeliveryServiceController.java",'@RequestMapping(path="/deliveries/{deliveryId}"',"Exposes delivery operations."),
    "ftgo-order-history-service":("business","OrderHistoryController.java",'@RequestMapping(path = "/orders")',"Exposes an application order read model."),
    "ftgo-api-gateway":("edge-api","/orders/OrderConfiguration.java",'.route(r -> r.path("/orders")',"Routes public HTTP requests to order services."),
    "dynamodblocal":("data","dynamodblocal/Dockerfile","FROM amazon/dynamodb-local","Application order-history read model depends on this datastore."),
}
LAKESIDE={
    "customer-core":("business","README.md","application that manages the personal data","Manages insurer customer records."),
    "customer-management-backend":("business","README.md","provides an HTTP resource API for the Customer Management frontend","Implements agent-facing customer-management functions."),
    "customer-management-frontend":("edge-api","customer-management-frontend/src/App.js","<Route exact","Browser UI for service operators."),
    "policy-management-backend":("business","InsuranceQuoteRequestProcessingResource.java",'@RequestMapping("/insurance-quote-requests")',"Processes insurance quote requests."),
    "policy-management-frontend":("edge-api","policy-management-frontend/src/router/index.js","path: '/policies/","Browser UI for policy management."),
    "customer-self-service-backend":("business","README.md","The Customer Self-Service backend","Supports customer quote and self-service operations. ambiguous: it also provides authentication endpoints."),
    "customer-self-service-frontend":("edge-api","README.md","The Customer Self-Service frontend","Public browser self-service portal."),
    "risk-management-server":("business","risk-management-server/index.js","generates a customer data report","Generates business risk reports. The same component subscribes to events."),
}
CURATED=dict(zip(SYSTEMS,(MEDIA,ROBOT,PIGGY,FTGO,LAKESIDE)))
EXCLUDED={
    ("dsb","dns-media"):("network-infrastructure","DNS proxy infrastructure rather than an application workload."),
    ("dsb","jaeger"):("monitoring","Tracing collector."),
    ("piggy","rabbitmq"):("monitoring","As documented in README, the broker transports Hystrix metrics to Turbine in this deployment."),
    ("piggy","monitoring"):("monitoring","Hystrix dashboard."),
    ("piggy","turbine-stream-service"):("monitoring","Aggregates Hystrix metrics."),
    ("ftgo","zipkin"):("monitoring","Tracing collector."),
    ("ftgo","kafka-gui"):("monitoring","Administrative Kafka inspection UI."),
    ("ftgo","dynamodblocal-init"):("one-off","Initializes DynamoDB schema and is not a resident application service."),
    ("lakeside","spring-boot-admin"):("monitoring","Spring Boot monitoring UI."),
}


def write(name, rows, fields=None):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    if (OUT/"EXTERNAL2_LABELS_v1.csv").exists():
        raise RuntimeError("External-2 labels have already been frozen")
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT.parent/"name-rule-external/EXTERNAL_LABELS_v1.csv").open(encoding="utf-8-sig",newline="") as f:
        old=list(csv.DictReader(f))
    old_names={r["service"] for r in old}
    same_family={r["service"] for r in old if r["system"]=="DeathStarBench Social Network"}
    pending=[]
    inventory=[]
    systems=[]
    overlap=[]
    for system,(key,manifest) in SYSTEMS.items():
        src=ExternalSource(key)
        lines=src.lines(manifest)
        entries=yaml.safe_load("\n".join(lines))["services"]
        counts=Counter()
        seen=set()
        for raw,entry in entries.items():
            n=raw.strip().lower()
            if n in seen:
                raise ValueError(f"Unresolved alias {system}/{n}")
            seen.add(n)
            line=next(i for i,x in enumerate(lines,1) if re.match(r"^  "+re.escape(raw)+r":",x))
            anchor=f"{src.url}{manifest}#L{line}-L{min(line+4,len(lines))}"
            exclusion=EXCLUDED.get((key,n))
            if key=="dsb" and n in same_family:
                exclusion=("same-family-name-overlap","Identical service identifier in external-1 Social Network. Excluded conservatively from the external-2 candidate pool.")
            if exclusion:
                kind,reason=exclusion
                if (key,n)==("piggy","rabbitmq"):
                    anchor+=" | "+src.evidence("README.md","pushes metrics to Turbine via Spring Cloud Bus")
                inventory.append(dict(system=system,raw=raw,service="",status="excluded",category=kind,reason=reason,evidence=anchor))
                counts["excluded"]+=1
                continue
            image=entry.get("image","")
            if n in CURATED[system]:
                label,suffix,marker,note=CURATED[system][n]
                evidence=anchor+" | "+src.evidence(suffix,marker,prefix="mediaMicroservices/" if key=="dsb" else "")
                if key=="piggy" and n=="auth-service":
                    evidence+=" | "+src.evidence("auth/controller/UserController.java",'@RequestMapping("/users")')
            elif (key=="dsb" and image.startswith(("mongo","redis","memcached"))) or (key=="piggy" and image=="sqshq/piggymetrics-mongodb"):
                label="data"
                evidence=anchor
                if key=="piggy":
                    evidence+=" | "+src.evidence("mongodb/Dockerfile","FROM mongo:")
                note="Separate application datastore or cache confirmed by the manifest image."
            else:
                raise ValueError(f"Unreviewed identity {system}/{n}")
            assert label in L1
            pending.append(dict(system=system,service=n,evidence=evidence,label_L1=label,note=note))
            inventory.append(dict(system=system,raw=raw,service=n,status="retained",category="workload",
                                  reason="Distinct application, datastore, or control-plane workload in the primary manifest.",evidence=anchor))
            if n in old_names:
                overlap.append(dict(system=system,service=n,external1_systems="|".join(sorted({r["system"] for r in old if r["service"]==n}))))
            counts["retained"]+=1
        repo,sha=SOURCES[key]
        systems.append(dict(system=system,repo=f"https://github.com/{repo}",commit=sha,manifest=manifest,
                            retained=counts["retained"],excluded=counts["excluded"]))
    assert 60<=len(pending)<=100
    assert len({(r["system"],r["service"]) for r in pending})==len(pending)
    write("EXTERNAL2_SYSTEMS.csv",systems)
    write("EXTERNAL2_IDENTITIES.csv",inventory)
    write("EXTERNAL2_NAME_OVERLAP.csv",overlap,["system","service","external1_systems"])
    write("EXTERNAL2_LABELS_TODO.csv",pending,["system","service","evidence","label_L1","note"])
    print(json.dumps({"services":len(pending),"systems":len(systems),"labels":dict(Counter(r["label_L1"] for r in pending)),
                      "exclusions":dict(Counter(r["category"] for r in inventory if r["status"]=="excluded")),
                      "ambiguous":sum("ambiguous" in r["note"] for r in pending),"distinct_system_name_overlaps":len(overlap)},indent=2))


if __name__=="__main__":
    main()
